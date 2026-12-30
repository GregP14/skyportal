#!/usr/bin/env python3
"""Benchmark V2 du moteur de triage Kilonova (Icare / keepaneye / notIcare).

Charge les candidats du groupe cible depuis la base SkyPortal locale via
`load_candidate_inputs()`, appelle `scan()` avec la configuration NRP/locale de
`config.yaml`, compare les prédictions aux tags humains de `manifest.jsonl`,
enregistre les résultats bruts en local (hors Git) et affiche un rapport
strictement anonymisé sur stdout.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sqlalchemy as sa
import yaml
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import selectinload

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselayer.app.env import load_env  # noqa: E402
from skyportal.models import Group, Source, User, init_db  # noqa: E402
from skyportal.utils.candidate_scanning import (  # noqa: E402
    ACTIVE_KN_FILTERS_LOWER,
    TAG_CANONICAL_MAP,
    load_candidate_inputs,
    scan,
)

TAG_ORDER = ("Icare", "keepaneye", "notIcare", "untagged")
PRED_ORDER = ("Icare", "keepaneye", "notIcare", "ERROR")
ID_PATTERN = re.compile(
    r"\b(?:ZTF\d{2}[a-z]{6,}|AT\d{4}[a-z]{2,}|SN\d{4}[a-z]{2,}|"
    r"LSST[A-Za-z0-9_-]{4,}|ATLAS\d{2}[a-z]{3,}|Gaia\d{2}[a-z]{2,})\b"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark du moteur Kilonova sur les candidats GRAMMA locaux."
    )
    parser.add_argument(
        "--group",
        default="GRAMMA",
        help="Nom du groupe SkyPortal local à évaluer (défaut: GRAMMA).",
    )
    parser.add_argument(
        "--manifest",
        default="data/benchmark_dataset/fritz_kilonova/manifest.jsonl",
        help="Chemin vers manifest.jsonl contenant la vérité terrain humaine.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/benchmark_dataset/fritz_kilonova/benchmark_runs",
        help="Dossier local (ignoré par Git) où sauvegarder les résultats complets.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Nombre maximal de candidats à évaluer (0 = tous).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optionnel : forcer un nom de modèle différent de config.yaml.",
    )
    parser.add_argument(
        "--use-triptych",
        action="store_true",
        help="Envoyer un triptyque [NEW|REF|SUB] unique au lieu des 3 vignettes séparées.",
    )
    return parser.parse_args()


def canonical_human_tag(tags: list[str] | None) -> str:
    """Resolve human Fritz tags into a single canonical KN triage label."""
    if not tags:
        return "untagged"
    mapped = {
        TAG_CANONICAL_MAP[t.strip().lower()]
        for t in tags
        if isinstance(t, str) and t.strip().lower() in TAG_CANONICAL_MAP
    }
    for priority in ("Icare", "keepaneye", "notIcare"):
        if priority in mapped:
            return priority
    return "untagged"


def load_ground_truth(manifest_path: Path) -> dict[str, dict[str, Any]]:
    gt: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists():
        return gt
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        oid = rec.get("obj_id")
        if not oid:
            continue
        gt_block = rec.get("ground_truth") or {}
        tags = gt_block.get("tags") or []
        gt[str(oid)] = {
            "human_tag": canonical_human_tag(tags),
            "raw_tags": tags,
            "num_comments": len(gt_block.get("comments") or []),
        }
    return gt


def redact_text(
    text: str,
    *,
    obj_id: str,
    tns_name: str | None = None,
    mpc_name: str | None = None,
) -> str:
    out = str(text or "")
    if obj_id:
        out = out.replace(obj_id, "<REDACTED_ID>")
    if tns_name:
        out = out.replace(str(tns_name), "<REDACTED_TNS>")
    if mpc_name:
        out = out.replace(str(mpc_name), "<REDACTED_MPC>")
    return ID_PATTERN.sub("<REDACTED_ID>", out)


def extract_quick_stats(inp: dict[str, Any]) -> dict[str, Any]:
    mjds = [
        float(p["mjd"])
        for p in (inp.get("photometry") or [])
        if p.get("mag") is not None and p.get("mjd") is not None
    ]
    span_d = round(max(mjds) - min(mjds), 1) if len(mjds) >= 2 else 0.0
    passed = inp.get("passed_filters") or []
    active_kn = [
        str(f) for f in passed if str(f).lower() in ACTIVE_KN_FILTERS_LOWER
    ]
    return {
        "n_det": len(mjds),
        "span_d": span_d,
        "active_kn_filters": active_kn,
        "has_classifications": bool(inp.get("classifications")),
    }


async def run_benchmark(args: argparse.Namespace) -> None:
    _, cfg = load_env()
    init_db(**cfg["database"])

    local_yaml = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8")) or {}
    ast_cfg = dict((local_yaml.get("app") or {}).get("assistant") or {})
    if args.model:
        ast_cfg["scanning_model"] = args.model
        ast_cfg["model"] = args.model

    active_model = ast_cfg.get("scanning_model") or ast_cfg.get("model") or "unknown"
    gt_map = load_ground_truth(Path(args.manifest))

    db = cfg["database"]
    url = (
        f"postgresql+psycopg://{db['user']}:{db.get('password') or ''}"
        f"@{db['host']}:{db['port']}/{db['database']}"
    )
    engine = create_async_engine(url)
    async_factory = async_sessionmaker(engine, expire_on_commit=False)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_file = out_dir / f"kilonova_bench_{ts}.jsonl"

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    confusion: Counter[tuple[str, str]] = Counter()
    phenomena_counts: Counter[str] = Counter()
    disagreements: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    try:
        async with async_factory() as session:
            user_opts = [
                selectinload(getattr(User, rel))
                for rel in ("roles", "acls", "groups", "streams")
                if hasattr(User, rel)
            ]
            admin = (
                await session.scalars(
                    sa.select(User).options(*user_opts).where(User.id == 1)
                )
            ).first()
            if admin is None:
                raise RuntimeError("Utilisateur admin (id=1) introuvable en base.")

            group = (
                await session.scalars(
                    Group.select(admin).where(Group.name == args.group)
                )
            ).first()
            if group is None:
                raise RuntimeError(f"Groupe '{args.group}' introuvable en base.")

            obj_ids = list(
                (
                    await session.scalars(
                        Source.select(admin, columns=[Source.obj_id])
                        .where(Source.group_id == group.id, Source.active.is_(True))
                        .order_by(Source.obj_id)
                    )
                ).all()
            )

            # Si --limit est actif, privilégier un échantillon mixte (keepaneye + notIcare)
            if args.limit > 0 and len(obj_ids) > args.limit:
                priority_ids = [
                    oid
                    for oid in obj_ids
                    if gt_map.get(oid, {}).get("human_tag") in ("Icare", "keepaneye")
                ]
                other_ids = [oid for oid in obj_ids if oid not in set(priority_ids)]
                obj_ids = (priority_ids[: max(1, args.limit // 2)] + other_ids)[
                    : args.limit
                ]

            total = len(obj_ids)
            print(
                f"Benchmark Kilonova | group={args.group} | model={active_model} | "
                f"candidates={total} | triptych={args.use_triptych}",
                flush=True,
            )

            with run_file.open("w", encoding="utf-8") as fh:
                for idx, oid in enumerate(obj_ids, start=1):
                    gt_info = gt_map.get(oid, {"human_tag": "untagged", "raw_tags": []})
                    human_tag = gt_info["human_tag"]
                    inp = await load_candidate_inputs(session, oid, admin)
                    if inp is None:
                        continue
                    qstats = extract_quick_stats(inp)
                    tns = inp.get("tns_name")
                    mpc = inp.get("mpc_name")

                    t0 = time.perf_counter()
                    try:
                        res = scan(inp, ast_cfg, use_triptych=args.use_triptych)
                        dt = round(time.perf_counter() - t0, 2)
                        latencies.append(dt)
                        ai_tag = res.get("recommended_tag") or "ERROR"
                        phenom = res.get("likely_phenomenon") or "Unknown"
                        conf = res.get("confidence") or "unknown"
                        confusion[(human_tag, ai_tag)] += 1
                        phenomena_counts[phenom] += 1

                        redacted_comment = redact_text(
                            res.get("scanner_comment") or "",
                            obj_id=oid,
                            tns_name=tns,
                            mpc_name=mpc,
                        )
                        match_flag = (
                            "N/A"
                            if human_tag == "untagged"
                            else ("MATCH" if ai_tag == human_tag else "DIFF")
                        )
                        print(
                            f"[{idx:02d}/{total:02d}] {dt:5.1f}s | human={human_tag:<9s} | "
                            f"ai={ai_tag:<9s} ({conf:<6s}) | {match_flag:<5s} | {phenom}",
                            flush=True,
                        )

                        rec = {
                            "sample": idx,
                            "obj_id": oid,
                            "human_tag": human_tag,
                            "ai_tag": ai_tag,
                            "likely_phenomenon": phenom,
                            "confidence": conf,
                            "latency_s": dt,
                            "stats": qstats,
                            "key_evidence": res.get("key_evidence") or [],
                            "scanner_comment": res.get("scanner_comment") or "",
                            "justification": res.get("justification") or "",
                        }
                        records.append(rec)
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()

                        if human_tag != "untagged" and ai_tag != human_tag:
                            disagreements.append(
                                {
                                    "sample": idx,
                                    "human_tag": human_tag,
                                    "ai_tag": ai_tag,
                                    "phenomenon": phenom,
                                    "confidence": conf,
                                    "n_det": qstats["n_det"],
                                    "span_d": qstats["span_d"],
                                    "active_kn_filters": qstats["active_kn_filters"],
                                    "redacted_comment": redacted_comment,
                                }
                            )
                    except Exception as exc:
                        dt = round(time.perf_counter() - t0, 2)
                        confusion[(human_tag, "ERROR")] += 1
                        err_msg = redact_text(
                            f"{type(exc).__name__}: {exc}",
                            obj_id=oid,
                            tns_name=tns,
                            mpc_name=mpc,
                        )
                        print(
                            f"[{idx:02d}/{total:02d}] {dt:5.1f}s | human={human_tag:<9s} | "
                            f"ERROR | {err_msg[:120]}",
                            flush=True,
                        )
                        errors.append({"sample": idx, "human_tag": human_tag, "error": err_msg})
                        fh.write(
                            json.dumps(
                                {
                                    "sample": idx,
                                    "obj_id": oid,
                                    "human_tag": human_tag,
                                    "error": err_msg,
                                    "latency_s": dt,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        fh.flush()
    finally:
        await engine.dispose()

    # Rapport final strictement anonymisé
    evaluated_tagged = sum(
        cnt
        for (ht, pt), cnt in confusion.items()
        if ht != "untagged" and pt != "ERROR"
    )
    exact_matches = sum(
        cnt
        for (ht, pt), cnt in confusion.items()
        if ht != "untagged" and ht == pt
    )
    total_attempted = sum(confusion.values())
    total_errors = len(errors)

    print("\n=== RÉSUMÉ ANONYMISÉ DU BENCHMARK ===")
    summary = {
        "model": active_model,
        "total_candidates": total_attempted,
        "successful": total_attempted - total_errors,
        "errors": total_errors,
        "error_rate_pct": round(100.0 * total_errors / total_attempted, 1)
        if total_attempted
        else 0.0,
        "tagged_evaluated": evaluated_tagged,
        "exact_agreement": f"{exact_matches}/{evaluated_tagged}",
        "exact_agreement_pct": round(100.0 * exact_matches / evaluated_tagged, 1)
        if evaluated_tagged
        else 0.0,
        "latency_s": {
            "mean": round(statistics.mean(latencies), 2) if latencies else None,
            "median": round(statistics.median(latencies), 2) if latencies else None,
            "min": round(min(latencies), 2) if latencies else None,
            "max": round(max(latencies), 2) if latencies else None,
        },
        "phenomena_distribution": dict(phenomena_counts.most_common()),
        "saved_local_run": str(run_file),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n=== MATRICE DE CONFUSION (lignes=Humain, colonnes=IA) ===")
    header = f"{'Human \\\\ AI':<12s} | " + " | ".join(f"{c:>9s}" for c in PRED_ORDER)
    print(header)
    print("-" * len(header))
    for ht in TAG_ORDER:
        row_vals = [confusion.get((ht, pt), 0) for pt in PRED_ORDER]
        if sum(row_vals) == 0:
            continue
        print(
            f"{ht:<12s} | " + " | ".join(f"{v:>9d}" for v in row_vals)
        )

    if disagreements:
        print(f"\n=== DÉSACCORDS ANONYMISÉS ({len(disagreements)}) ===")
        print(json.dumps(disagreements, indent=2, ensure_ascii=False))


def main() -> None:
    args = parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
