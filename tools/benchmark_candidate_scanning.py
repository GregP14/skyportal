#!/usr/bin/env python3
"""Offline benchmark and threshold calibration for SkyPortal AI candidate scanning.

Evaluates a multimodal VLM on exported SkyPortal candidates (manifest.jsonl),
enforces local-only routing for private streams (e.g., GRAMMA / ZTF partnership),
logs per-candidate latency and raw VLM observations to disk, computes confusion
matrices against human ground truth (`is_source`), and runs a grid search to
calibrate `ScoringPolicy` weights and decision thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import requests

# Ensure repository root is importable even if PYTHONPATH=. is omitted
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skyportal.utils.candidate_scanning import (  # noqa: E402
    LLMProviderConfig,
    PrivacyViolationError,
    ScoringPolicy,
    build_scanning_messages,
    compute_scan_score,
    detect_private_data,
    extract_annotation_score,
    is_local_url,
    load_llm_config,
    parse_model_response,
    resolve_thumbnails,
    summarize_annotations,
    summarize_photometry,
)


def query_vlm_endpoint(
    messages: list[dict[str, Any]],
    *,
    llm_config: LLMProviderConfig,
    is_private: bool,
    disable_thinking: bool = False,
) -> tuple[str, float]:
    """Send multimodal messages to local or remote VLM and return (raw_text, latency_s)."""
    if is_private:
        if not llm_config.local_base_url or not llm_config.local_model:
            raise PrivacyViolationError(
                "Private candidate detected (GRAMMA/Caltech), but local VLM is not configured. "
                "Set --local-base-url and --local-model (e.g., Ollama on http://localhost:11434/v1)."
            )
        target_url = llm_config.local_base_url
        target_key = llm_config.local_api_key
        target_model = llm_config.local_model
    else:
        target_url = llm_config.base_url
        target_key = llm_config.api_key
        target_model = llm_config.model

    if is_private and not is_local_url(target_url):
        raise PrivacyViolationError(
            f"Refusing to send private candidate data to non-local URL: {target_url}"
        )

    endpoint = f"{target_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if target_key:
        headers["Authorization"] = f"Bearer {target_key}"

    payload: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "temperature": llm_config.temperature,
        "max_tokens": llm_config.max_tokens,
    }
    if disable_thinking:
        # Supported by NRP / vLLM / SGLang endpoints (Qwen3, Gemma 4) to keep latency low
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    t0 = time.perf_counter()
    response = requests.post(
        endpoint, headers=headers, json=payload, timeout=llm_config.timeout
    )
    latency_s = time.perf_counter() - t0
    if response.status_code >= 400:
        raise RuntimeError(
            f"VLM HTTP {response.status_code} from {endpoint}: {response.text[:300]}"
        )

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise ValueError(f"Empty choices returned by {endpoint}")
    content = (choices[0].get("message") or {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Empty message content returned by {endpoint}")
    return content, latency_s


def load_manifest(
    manifest_path: Path, limit: int | None = None
) -> list[dict[str, Any]]:
    """Load JSONL records from a benchmark manifest, optionally taking a balanced subset."""
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if limit is None or limit >= len(records):
        return records

    # Build a balanced stratified sample between is_source=True and is_source=False
    positives = [r for r in records if (r.get("ground_truth") or {}).get("is_source")]
    negatives = [
        r for r in records if not (r.get("ground_truth") or {}).get("is_source")
    ]
    half = limit // 2
    sampled = positives[:half] + negatives[: limit - half]
    if len(sampled) < limit:
        seen = {r["obj_id"] for r in sampled}
        for r in records:
            if r["obj_id"] not in seen:
                sampled.append(r)
                if len(sampled) >= limit:
                    break
    return sampled


def evaluate_observations(
    observations: list[dict[str, Any]],
    policy: ScoringPolicy,
) -> dict[str, Any]:
    """Compute confusion matrix and astronomical classification metrics for a ScoringPolicy."""
    counts = {
        "true_save": 0,
        "true_review": 0,
        "true_reject": 0,
        "false_save": 0,
        "false_review": 0,
        "false_reject": 0,
    }
    scored_rows: list[dict[str, Any]] = []

    for obs in observations:
        if obs.get("error"):
            continue
        is_source = bool(obs.get("is_source"))
        res = compute_scan_score(
            drb=obs.get("drb"),
            clean_point_source=bool(obs["clean_point_source"]),
            defects=obs.get("defects") or [],
            annotation_score=obs.get("annotation_score"),
            policy=policy,
        )
        action = res["suggested_action"]
        prefix = "true" if is_source else "false"
        counts[f"{prefix}_{action}"] += 1
        scored_rows.append(
            {
                "obj_id": obs["obj_id"],
                "is_source": is_source,
                "score": res["score"],
                "image_quality": res["image_quality"],
                "suggested_action": action,
                "clean_point_source": obs["clean_point_source"],
                "defects": obs.get("defects") or [],
            }
        )

    total_pos = counts["true_save"] + counts["true_review"] + counts["true_reject"]
    total_neg = counts["false_save"] + counts["false_review"] + counts["false_reject"]
    total = total_pos + total_neg

    # Strict save precision/recall (save vs non-save)
    tp_save = counts["true_save"]
    fp_save = counts["false_save"]
    fn_save = counts["true_review"] + counts["true_reject"]
    save_precision = tp_save / (tp_save + fp_save) if (tp_save + fp_save) else 0.0
    save_recall = tp_save / total_pos if total_pos else 0.0
    save_f1 = (
        2 * save_precision * save_recall / (save_precision + save_recall)
        if (save_precision + save_recall)
        else 0.0
    )

    # Safety metric: fraction of real sources mistakenly sent to 'reject'
    missed_real_rate = counts["true_reject"] / total_pos if total_pos else 0.0
    # Workload reduction: fraction of non-sources filtered out into 'reject'
    artifact_reject_rate = counts["false_reject"] / total_neg if total_neg else 0.0
    # Non-reject recall (real sources kept in save or review)
    kept_real_rate = (
        (counts["true_save"] + counts["true_review"]) / total_pos if total_pos else 0.0
    )

    # Science-weighted utility score for grid search:
    # - Rewards true saves (+2.0) and true artifact rejections (+1.5)
    # - Heavily penalizes rejecting a real source (-4.0) and false saves (-1.5)
    # - Slightly penalizes leaving items ambiguous in 'review' (-0.25)
    utility = (
        2.0 * counts["true_save"]
        + 1.5 * counts["false_reject"]
        - 4.0 * counts["true_reject"]
        - 1.5 * counts["false_save"]
        - 0.25 * (counts["true_review"] + counts["false_review"])
    ) / max(1, total)

    return {
        "total_evaluated": total,
        "total_positives": total_pos,
        "total_negatives": total_neg,
        "counts": counts,
        "save_precision": round(save_precision, 4),
        "save_recall": round(save_recall, 4),
        "save_f1": round(save_f1, 4),
        "kept_real_rate": round(kept_real_rate, 4),
        "missed_real_rate": round(missed_real_rate, 4),
        "artifact_reject_rate": round(artifact_reject_rate, 4),
        "utility": round(utility, 4),
        "scored_rows": scored_rows,
    }


def grid_search_policy(
    observations: list[dict[str, Any]],
) -> tuple[ScoringPolicy, dict[str, Any]]:
    """Find the ScoringPolicy maximizing astronomical utility on cached VLM observations."""
    best_policy = ScoringPolicy()
    best_metrics = evaluate_observations(observations, best_policy)

    for unclean_base in (0.15, 0.20, 0.25, 0.30, 0.35):
        for penalty in (0.10, 0.15, 0.20, 0.25):
            for save_th in (0.65, 0.70, 0.75, 0.80, 0.85):
                for reject_th in (0.25, 0.30, 0.35, 0.40, 0.45):
                    if reject_th >= save_th:
                        continue
                    candidate_policy = ScoringPolicy(
                        unclean_base_score=unclean_base,
                        defect_penalty=penalty,
                        save_threshold=save_th,
                        reject_threshold=reject_th,
                    )
                    metrics = evaluate_observations(observations, candidate_policy)
                    if metrics["utility"] > best_metrics["utility"]:
                        best_policy = candidate_policy
                        best_metrics = metrics

    return best_policy, best_metrics


def print_report(
    title: str,
    policy: ScoringPolicy,
    metrics: dict[str, Any],
    latencies: list[float] | None = None,
) -> None:
    """Print a readable summary table of benchmark and calibration metrics."""
    c = metrics["counts"]
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)
    print(
        f"Policy: unclean_base={policy.unclean_base_score}, penalty={policy.defect_penalty}, "
        f"save_threshold={policy.save_threshold}, reject_threshold={policy.reject_threshold}"
    )
    if latencies:
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        print(
            f"Latency (n={len(latencies)}): mean={statistics.mean(latencies):.2f}s | "
            f"median={statistics.median(latencies):.2f}s | p95={sorted_lat[p95_idx]:.2f}s"
        )

    print("\nConfusion Matrix (Ground Truth vs Suggested Action):")
    print(
        f"  Confirmed Sources (is_source=True,  n={metrics['total_positives']:2d}): "
        f"save={c['true_save']:2d} | review={c['true_review']:2d} | reject={c['true_reject']:2d}"
    )
    print(
        f"  Unsaved/Rejected  (is_source=False, n={metrics['total_negatives']:2d}): "
        f"save={c['false_save']:2d} | review={c['false_review']:2d} | reject={c['false_reject']:2d}"
    )

    print("\nKey Metrics:")
    print(f"  Save Precision:         {metrics['save_precision'] * 100:5.1f}%")
    print(f"  Save Recall:            {metrics['save_recall'] * 100:5.1f}%")
    print(f"  Save F1-Score:          {metrics['save_f1'] * 100:5.1f}%")
    print(
        f"  Real Sources Kept:      {metrics['kept_real_rate'] * 100:5.1f}% (save + review)"
    )
    print(
        f"  Missed Real Rate:       {metrics['missed_real_rate'] * 100:5.1f}% (real -> reject)"
    )
    print(
        f"  Artifact Reject Rate:   {metrics['artifact_reject_rate'] * 100:5.1f}% (unsaved -> reject)"
    )
    print(f"  Science Utility Score:  {metrics['utility']:+.4f}")


def run_benchmark(args: argparse.Namespace) -> None:
    """Execute VLM inference on the manifest (or reload cached observations) and calibrate."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    default_obs_name = (
        "observations_triptych.jsonl" if args.triptych else "observations.jsonl"
    )
    obs_path = (
        Path(args.observations_file)
        if args.observations_file
        else (output_dir / default_obs_name)
    )

    observations: list[dict[str, Any]] = []

    if args.calibrate_only:
        if not obs_path.exists():
            raise SystemExit(f"Error: Observations file not found: {obs_path}")
        manifest_ann_scores: dict[str, float | None] = {}
        manifest_path = Path(args.manifest)
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as mfh:
                for line in mfh:
                    if line.strip():
                        rec = json.loads(line)
                        ann_sc, _ = extract_annotation_score(rec.get("annotations"))
                        manifest_ann_scores[rec["obj_id"]] = ann_sc
        with obs_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    obs_row = json.loads(line)
                    if (
                        obs_row.get("annotation_score") is None
                        and obs_row.get("obj_id") in manifest_ann_scores
                    ):
                        obs_row["annotation_score"] = manifest_ann_scores[
                            obs_row["obj_id"]
                        ]
                    observations.append(obs_row)
        print(f"Loaded {len(observations)} cached VLM observations from {obs_path}")
    else:
        manifest_path = Path(args.manifest).resolve()
        if not manifest_path.exists():
            raise SystemExit(f"Error: Manifest file not found: {manifest_path}")

        records = load_manifest(manifest_path, limit=args.limit)
        base_cfg = load_llm_config()
        llm_config = LLMProviderConfig(
            base_url=(args.base_url or base_cfg.base_url).rstrip("/"),
            api_key=args.api_key or base_cfg.api_key,
            model=args.model or base_cfg.model,
            local_base_url=(
                (args.local_base_url or base_cfg.local_base_url).rstrip("/")
                if (args.local_base_url or base_cfg.local_base_url)
                else None
            ),
            local_api_key=args.local_api_key or base_cfg.local_api_key,
            local_model=args.local_model or base_cfg.local_model,
            timeout=args.timeout,
        )

        print(f"Loaded {len(records)} records from {manifest_path}")
        print(
            f"Configured endpoints -> remote={llm_config.base_url} ({llm_config.model}) | "
            f"local={llm_config.local_base_url} ({llm_config.local_model})"
        )

        completed_ids: set[str] = set()
        if args.resume and obs_path.exists():
            with obs_path.open("r", encoding="utf-8") as prev_fh:
                for line in prev_fh:
                    if not line.strip():
                        continue
                    prev_entry = json.loads(line)
                    if not prev_entry.get("error"):
                        observations.append(prev_entry)
                        completed_ids.add(prev_entry["obj_id"])
            if completed_ids:
                records = [r for r in records if r["obj_id"] not in completed_ids]
                print(
                    f"Resuming: {len(completed_ids)} completed observations kept, "
                    f"{len(records)} remaining."
                )

        file_mode = "a" if (args.resume and completed_ids) else "w"
        with obs_path.open(file_mode, encoding="utf-8") as out_fh:
            for idx, rec in enumerate(records, start=1):
                obj_id = rec["obj_id"]
                is_source = bool((rec.get("ground_truth") or {}).get("is_source"))
                is_private, privacy_reasons = detect_private_data(
                    photometry=rec.get("photometry"),
                    annotations=rec.get("annotations"),
                    passed_filters=rec.get("passed_filters"),
                    saved_groups=(rec.get("ground_truth") or {}).get("saved_groups"),
                )

                try:
                    encoded_images, missing_images = resolve_thumbnails(
                        rec.get("thumbnails"),
                        base_dir=manifest_path.parent,
                    )
                    phot_summary = summarize_photometry(rec.get("photometry"))
                    ann_summary = summarize_annotations(rec.get("annotations"))
                    messages = build_scanning_messages(
                        obj_id=obj_id,
                        encoded_images=encoded_images,
                        photometry_summary=phot_summary,
                        annotations_summary=ann_summary,
                        drb=rec.get("drb"),
                        ra=rec.get("ra"),
                        dec=rec.get("dec"),
                        use_triptych=args.triptych,
                    )
                    raw_text, latency_s = query_vlm_endpoint(
                        messages,
                        llm_config=llm_config,
                        is_private=is_private,
                        disable_thinking=args.disable_thinking,
                    )
                    parsed = parse_model_response(raw_text)
                    ann_score, _ = extract_annotation_score(rec.get("annotations"))
                    entry = {
                        "obj_id": obj_id,
                        "is_source": is_source,
                        "is_private": is_private,
                        "privacy_reasons": privacy_reasons,
                        "drb": rec.get("drb"),
                        "annotation_score": ann_score,
                        "clean_point_source": parsed["clean_point_source"],
                        "defects": parsed["defects"],
                        "justification": parsed["justification"],
                        "missing_images": missing_images,
                        "latency_s": round(latency_s, 3),
                        "error": None,
                    }
                    print(
                        f"[{idx:2d}/{len(records)}] {obj_id:<18} | gt={str(is_source):<5} | "
                        f"clean={str(parsed['clean_point_source']):<5} | "
                        f"defects={parsed['defects']} | {latency_s:.2f}s"
                    )
                except PrivacyViolationError:
                    raise
                except Exception as exc:
                    entry = {
                        "obj_id": obj_id,
                        "is_source": is_source,
                        "is_private": is_private,
                        "drb": rec.get("drb"),
                        "error": str(exc),
                    }
                    print(
                        f"[{idx:2d}/{len(records)}] {obj_id:<18} | ERROR: {exc}",
                        file=sys.stderr,
                    )

                observations.append(entry)
                out_fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                out_fh.flush()

        print(f"\nSaved raw VLM observations to {obs_path}")

    latencies = [
        o["latency_s"] for o in observations if not o.get("error") and "latency_s" in o
    ]
    errors = [o for o in observations if o.get("error")]
    if errors:
        print(
            f"Warning: {len(errors)}/{len(observations)} candidates failed during VLM inference."
        )

    default_policy = ScoringPolicy()
    default_metrics = evaluate_observations(observations, default_policy)
    print_report(
        "BASELINE RESULTS (Default ScoringPolicy)",
        default_policy,
        default_metrics,
        latencies,
    )

    best_policy, best_metrics = grid_search_policy(observations)
    print_report(
        "CALIBRATED RESULTS (Grid-Search Optimal ScoringPolicy)",
        best_policy,
        best_metrics,
    )

    report_name = (
        "calibration_report_triptych.json"
        if args.triptych
        else "calibration_report.json"
    )
    summary_path = output_dir / report_name
    report_payload = {
        "default_policy": asdict(default_policy),
        "default_metrics": {
            k: v for k, v in default_metrics.items() if k != "scored_rows"
        },
        "calibrated_policy": asdict(best_policy),
        "calibrated_metrics": {
            k: v for k, v in best_metrics.items() if k != "scored_rows"
        },
        "latency_summary": {
            "count": len(latencies),
            "mean_s": round(statistics.mean(latencies), 3) if latencies else None,
            "median_s": round(statistics.median(latencies), 3) if latencies else None,
        },
    }
    summary_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"\nSaved calibration report to {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multimodal scanning benchmark and calibrate ScoringPolicy thresholds."
    )
    parser.add_argument(
        "--manifest",
        default="data/benchmark_dataset/private/manifest.jsonl",
        help="Path to input benchmark manifest.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/benchmark_dataset/results",
        help="Directory to write observations.jsonl and calibration_report.json.",
    )
    parser.add_argument(
        "--observations-file",
        default=None,
        help="Optional explicit path to observations.jsonl.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional balanced subset size (e.g., 10 for a quick smoke test before all 60).",
    )
    parser.add_argument(
        "--calibrate-only",
        action="store_true",
        help="Skip VLM calls and re-run threshold calibration on existing observations.jsonl.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Remote OpenAI-compatible VLM base URL for public candidates (e.g., NRP).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for remote VLM endpoint.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name on remote endpoint (e.g., qwen3 or qwen3-small on NRP).",
    )
    parser.add_argument(
        "--local-base-url",
        default=None,
        help="Local OpenAI-compatible VLM base URL for private candidates (e.g., http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--local-api-key",
        default=None,
        help="API key for local VLM endpoint (default: ollama).",
    )
    parser.add_argument(
        "--local-model",
        default=None,
        help="Local vision model name (e.g., qwen2.5vl:7b or gemma3:12b).",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=false (recommended on NRP qwen3/gemma).",
    )
    parser.add_argument(
        "--triptych",
        action="store_true",
        help="Combine (new, ref, sub) into a single labeled [NEW | REF | SUB] horizontal image.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip candidates already logged without error in observations file and append new ones.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-request VLM timeout in seconds (default: 90).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
