#!/usr/bin/env python3
"""Inspect exported SkyPortal benchmark manifests and diagnose API source payloads."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests


def summarize_manifest(manifest_path: Path) -> None:
    """Print summary statistics and sample records for a JSONL manifest file."""
    if not manifest_path.exists():
        print(f"[missing] {manifest_path}")
        return

    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print("=" * 72)
    print(f"Manifest: {manifest_path} ({len(records)} records)")
    print("=" * 72)
    if not records:
        return

    thumb_counts: Counter[str] = Counter()
    complete_triplets = 0
    source_count = 0
    with_annotations = 0
    with_drb = 0
    privacy_reasons: Counter[str] = Counter()

    for rec in records:
        thumbs = rec.get("thumbnails") or {}
        for t_type in thumbs:
            thumb_counts[t_type] += 1
        if all(k in thumbs for k in ("new", "ref", "sub")):
            complete_triplets += 1

        gt = rec.get("ground_truth") or {}
        if gt.get("is_source"):
            source_count += 1

        if rec.get("annotations"):
            with_annotations += 1
        if rec.get("drb") is not None:
            with_drb += 1

        for reason in (rec.get("privacy") or {}).get("reasons") or []:
            privacy_reasons[reason.split(":", 1)[0]] += 1

    print(f"  Confirmed sources (is_source=True): {source_count}/{len(records)}")
    print(f"  Complete 3-thumbnail triplets (new+ref+sub): {complete_triplets}/{len(records)}")
    print(f"  Thumbnails by type: {dict(thumb_counts)}")
    print(f"  Records with drb score: {with_drb}/{len(records)}")
    print(f"  Records with auto-annotations: {with_annotations}/{len(records)}")
    if privacy_reasons:
        print(f"  Privacy triggers: {dict(privacy_reasons)}")

    print("\n  Sample records (first 3):")
    for rec in records[:3]:
        ann_origins = [
            a.get("origin") for a in (rec.get("annotations") or []) if isinstance(a, dict)
        ]
        print(
            f"    - {rec.get('obj_id')} | is_source={(rec.get('ground_truth') or {}).get('is_source')} "
            f"| drb={rec.get('drb')} | thumbs={list((rec.get('thumbnails') or {}).keys())} "
            f"| annotations={ann_origins[:5]} | privacy={(rec.get('privacy') or {}).get('reasons')}"
        )


def probe_sources_thumbnails(base_url: str, token: str) -> None:
    """Fetch a few items from /api/sources to inspect how thumbnails are structured."""
    url = urljoin(base_url.rstrip("/") + "/", "api/sources")
    headers = {"Authorization": f"token {token}", "Accept": "application/json"}
    resp = requests.get(
        url,
        headers=headers,
        params={"numPerPage": 5, "pageNumber": 1, "includeThumbnails": "true"},
        timeout=30,
    )
    resp.raise_for_status()
    sources = (resp.json().get("data") or {}).get("sources") or []

    print("\n" + "=" * 72)
    print(f"Live probe of /api/sources ({len(sources)} items)")
    print("=" * 72)
    for src in sources:
        obj_id = src.get("id")
        thumbs = src.get("thumbnails")
        if isinstance(thumbs, list):
            thumb_summary = [
                {"type": t.get("type"), "has_public_url": bool(t.get("public_url"))}
                for t in thumbs
                if isinstance(t, dict)
            ]
        else:
            thumb_summary = thumbs
        print(f"  - {obj_id} | score={src.get('score')} | thumbnails={thumb_summary}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect exported SkyPortal benchmark datasets."
    )
    parser.add_argument(
        "--dataset-dir",
        default="data/benchmark_dataset",
        help="Root directory of the exported benchmark dataset.",
    )
    parser.add_argument(
        "--probe-sources",
        action="store_true",
        help="Also query /api/sources on SkyPortal to inspect thumbnail fields.",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="SkyPortal instance URL (default: $SKYPORTAL_URL or https://fritz.science).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="SkyPortal personal API token (default: $SKYPORTAL_TOKEN).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    for partition in ("public", "private"):
        summarize_manifest(dataset_dir / partition / "manifest.jsonl")

    if args.probe_sources:
        token = args.token or os.environ.get("SKYPORTAL_TOKEN")
        base_url = args.base_url or os.environ.get("SKYPORTAL_URL") or "https://fritz.science"
        if not token:
            print("\n[warn] Skipping --probe-sources because SKYPORTAL_TOKEN is not set.")
        else:
            probe_sources_thumbnails(base_url, token)


if __name__ == "__main__":
    main()