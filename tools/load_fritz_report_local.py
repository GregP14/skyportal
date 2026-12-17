#!/usr/bin/env python3
"""Load exported Fritz candidates from manifest.jsonl into a local SkyPortal instance.

Creates the demo group, stream, filters, instruments, taxonomy, candidates,
sources, thumbnails, photometry, annotations, and classifications via the local
SkyPortal REST API. Terminal output is strictly redacted (no private obj_ids).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests


def build_session(token: str, timeout: float = 30.0) -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "Authorization": f"token {token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
    )
    session.request_timeout = timeout  # type: ignore[attr-defined]
    return session


def api_request(
    session: requests.Session,
    base_url: str,
    method: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    allow_error: bool = False,
) -> dict[str, Any]:
    url = urljoin(base_url.rstrip("/") + "/", endpoint.lstrip("/"))
    timeout = getattr(session, "request_timeout", 30.0)
    resp = session.request(method, url, json=payload, params=params, timeout=timeout)
    try:
        body = resp.json()
    except Exception:
        body = {"status": "error", "message": resp.text[:300]}

    if resp.status_code >= 400 or body.get("status") == "error":
        if allow_error:
            return {"status": "error", "code": resp.status_code, "message": body.get("message", resp.text[:250])}
        raise RuntimeError(
            f"{method} {endpoint} failed ({resp.status_code}): {body.get('message', resp.text[:250])}"
        )
    return body


def ensure_group(session: requests.Session, base_url: str, name: str) -> int:
    resp = api_request(session, base_url, "GET", "/api/groups")
    data = resp.get("data", {})
    groups = data.get("all_groups") or data.get("user_groups") or []
    for g in groups:
        if g.get("name") == name:
            return int(g["id"])
    created = api_request(session, base_url, "POST", "/api/groups", {"name": name})
    return int(created["data"]["id"])


def ensure_stream(session: requests.Session, base_url: str, name: str, group_id: int) -> int:
    resp = api_request(session, base_url, "GET", "/api/streams", allow_error=True)
    stream_id: int | None = None
    if resp.get("status") == "success":
        for s in resp.get("data") or []:
            if s.get("name") == name:
                stream_id = int(s["id"])
                break
    if stream_id is None:
        created = api_request(session, base_url, "POST", "/api/streams", {"name": name})
        stream_id = int(created["data"]["id"])

    # Attach stream to group (ignore if already attached)
    api_request(
        session,
        base_url,
        "POST",
        f"/api/groups/{group_id}/streams",
        {"stream_id": stream_id},
        allow_error=True,
    )
    return stream_id


def ensure_filters(
    session: requests.Session,
    base_url: str,
    filter_names: set[str],
    group_id: int,
    stream_id: int,
) -> dict[str, int]:
    resp = api_request(session, base_url, "GET", "/api/filters")
    existing: dict[str, int] = {}
    for f in resp.get("data") or []:
        if f.get("group_id") == group_id and f.get("name"):
            existing[str(f["name"])] = int(f["id"])

    mapping: dict[str, int] = {}
    for fname in sorted(filter_names):
        if fname in existing:
            mapping[fname] = existing[fname]
        else:
            created = api_request(
                session,
                base_url,
                "POST",
                "/api/filters",
                {"name": fname, "group_id": group_id, "stream_id": stream_id},
            )
            mapping[fname] = int(created["data"]["id"])
    return mapping


def ensure_telescope(session: requests.Session, base_url: str) -> int:
    resp = api_request(session, base_url, "GET", "/api/telescope")
    telescopes = resp.get("data") or []
    if telescopes:
        return int(telescopes[0]["id"])
    created = api_request(
        session,
        base_url,
        "POST",
        "/api/telescope",
        {
            "name": "Fritz Demo Telescope",
            "nickname": "FDT",
            "diameter": 1.2,
            "lat": 33.3563,
            "lon": -116.865,
            "elevation": 1712.0,
            "robotic": True,
            "fixed_location": True,
        },
    )
    return int(created["data"]["id"])


def ensure_instruments(
    session: requests.Session,
    base_url: str,
    needed_filters_by_inst: dict[str, set[str]],
) -> dict[str, tuple[int, set[str]]]:
    resp = api_request(session, base_url, "GET", "/api/instrument")
    existing: dict[str, tuple[int, set[str]]] = {}
    for inst in resp.get("data") or []:
        name = inst.get("name")
        if name:
            existing[str(name)] = (int(inst["id"]), set(inst.get("filters") or []))

    telescope_id = ensure_telescope(session, base_url)
    for inst_name, bandpasses in needed_filters_by_inst.items():
        if inst_name in existing:
            continue
        payload = {
            "name": inst_name,
            "type": "imager",
            "band": "optical",
            "telescope_id": telescope_id,
            "filters": sorted(bandpasses) or ["ztfg", "ztfr", "ztfi"],
        }
        created = api_request(session, base_url, "POST", "/api/instrument", payload, allow_error=True)
        if created.get("status") == "success":
            existing[inst_name] = (int(created["data"]["id"]), set(payload["filters"]))
        else:
            print(f"  [warn] Could not create instrument '{inst_name}': {created.get('message')}", file=sys.stderr)
    return existing


def ensure_taxonomy(
    session: requests.Session,
    base_url: str,
    class_names: set[str],
    group_id: int,
) -> int | None:
    if not class_names:
        return None
    tax_name = "Fritz Kilonova Demo Taxonomy"
    resp = api_request(session, base_url, "GET", "/api/taxonomy", allow_error=True)
    if resp.get("status") == "success":
        for tax in resp.get("data") or []:
            if tax.get("name") == tax_name:
                return int(tax["id"])

    hierarchy = {
        "class": "Transient",
        "subclasses": [{"class": cname} for cname in sorted(class_names)],
    }
    created = api_request(
        session,
        base_url,
        "POST",
        "/api/taxonomy",
        {
            "name": tax_name,
            "version": "1.0",
            "hierarchy": hierarchy,
            "group_ids": [group_id],
            "provenance": "local-demo-loader",
        },
        allow_error=True,
    )
    if created.get("status") == "success":
        return int(created["data"]["taxonomy_id"])
    print(f"  [warn] Could not create taxonomy: {created.get('message')}", file=sys.stderr)
    return None


def extract_filter_names(rec: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for c in rec.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        filt = c.get("filter")
        if isinstance(filt, dict) and filt.get("name"):
            names.append(str(filt["name"]))
        elif c.get("filter_id") is not None:
            names.append(f"fritz_filter_{c['filter_id']}")
    for pf in rec.get("passed_filters") or []:
        if isinstance(pf, dict) and pf.get("name"):
            names.append(str(pf["name"]))
    return list(dict.fromkeys(names)) or ["fritz_kilonova_default"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inject exported Fritz candidates into a local SkyPortal instance."
    )
    parser.add_argument(
        "--dataset-dir",
        default="data/benchmark_dataset/fritz_kilonova",
        help="Directory containing manifest.jsonl and thumbnails/.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LOCAL_SKYPORTAL_URL", "http://localhost:5000"),
        help="Local SkyPortal URL (default: http://localhost:5000).",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Local SkyPortal API token (defaults to LOCAL_SKYPORTAL_TOKEN env var).",
    )
    parser.add_argument(
        "--group-name",
        default="GRAMMA",
        help="Target group name in local SkyPortal.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of candidates to inject (0 = all).",
    )
    parser.add_argument(
        "--include-gcn-annotations",
        action="store_true",
        help="Include GCN-crossmatch annotations (skipped by default in local DB to avoid missing-event UI errors).",
    )
    parser.add_argument(
        "--import-ground-truth",
        action="store_true",
        help="Also import human comments (disabled by default to keep AI evaluation blind).",
    )
    args = parser.parse_args()

    token = args.token or os.environ.get("LOCAL_SKYPORTAL_TOKEN")
    if not token:
        raise SystemExit("Error: missing local API token (set LOCAL_SKYPORTAL_TOKEN or pass --token).")

    dataset_dir = Path(args.dataset_dir).resolve()
    manifest_path = dataset_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise SystemExit(f"Error: manifest not found at {manifest_path}")

    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        records = records[: args.limit]

    print(f"Preparing to inject {len(records)} candidates into {args.base_url}...")
    session = build_session(token)

    # 1. Setup group, stream, filters, instruments, taxonomy
    group_id = ensure_group(session, args.base_url, args.group_name)
    stream_id = ensure_stream(session, args.base_url, "Fritz Demo Stream", group_id)

    all_filter_names: set[str] = set()
    needed_filters_by_inst: dict[str, set[str]] = defaultdict(set)
    all_class_names: set[str] = set()

    for rec in records:
        all_filter_names.update(extract_filter_names(rec))
        for pt in rec.get("photometry") or []:
            if isinstance(pt, dict) and pt.get("instrument_name") and pt.get("filter"):
                needed_filters_by_inst[str(pt["instrument_name"])].add(str(pt["filter"]))
        for cl in rec.get("classifications") or []:
            if isinstance(cl, dict) and cl.get("classification"):
                all_class_names.add(str(cl["classification"]))

    filter_map = ensure_filters(session, args.base_url, all_filter_names, group_id, stream_id)
    inst_map = ensure_instruments(session, args.base_url, needed_filters_by_inst)
    taxonomy_id = ensure_taxonomy(session, args.base_url, all_class_names, group_id)

    print(
        f"Local setup ready: group_id={group_id}, filters={len(filter_map)}, "
        f"instruments={len(inst_map)}, taxonomy_id={taxonomy_id}"
    )

    stats = Counter()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

    for idx, rec in enumerate(records, start=1):
        obj_id = rec["obj_id"]
        f_names = extract_filter_names(rec)
        f_ids = [filter_map[fn] for fn in f_names if fn in filter_map]

        passed_at = now_iso
        for c in rec.get("candidates") or []:
            if isinstance(c, dict) and c.get("passed_at"):
                passed_at = str(c["passed_at"])
                break

        # 2. Candidate
        cand_payload: dict[str, Any] = {
            "id": obj_id,
            "ra": rec.get("ra"),
            "dec": rec.get("dec"),
            "filter_ids": f_ids,
            "passed_at": passed_at,
        }
        if rec.get("score") is not None:
            cand_payload["score"] = rec["score"]
        if rec.get("redshift") is not None:
            cand_payload["redshift"] = rec["redshift"]
        if rec.get("tns_name"):
            cand_payload["tns_name"] = rec["tns_name"]
        if rec.get("origin"):
            cand_payload["origin"] = rec["origin"]

        res_c = api_request(session, args.base_url, "POST", "/api/candidates", cand_payload, allow_error=True)
        if res_c.get("status") == "success":
            stats["candidates_ok"] += 1
        else:
            stats["candidates_err"] += 1
            print(f"  [warn] item #{idx} candidate POST failed: {res_c.get('message')}", file=sys.stderr)
            continue

        # 3. Save as source in demo group
        src_payload: dict[str, Any] = {
            "id": obj_id,
            "ra": rec.get("ra"),
            "dec": rec.get("dec"),
            "group_ids": [group_id],
        }
        if rec.get("redshift") is not None:
            src_payload["redshift"] = rec["redshift"]
        if rec.get("tns_name"):
            src_payload["tns_name"] = rec["tns_name"]
        res_s = api_request(session, args.base_url, "POST", "/api/sources", src_payload, allow_error=True)
        if res_s.get("status") == "success":
            stats["sources_ok"] += 1

        # 4. Thumbnails
        for ttype, rel_path in (rec.get("thumbnails") or {}).items():
            thumb_file = dataset_dir / rel_path
            if not thumb_file.exists():
                continue
            b64 = base64.b64encode(thumb_file.read_bytes()).decode("ascii")
            res_t = api_request(
                session,
                args.base_url,
                "POST",
                "/api/thumbnail",
                {"obj_id": obj_id, "data": b64, "ttype": ttype},
                allow_error=True,
            )
            if res_t.get("status") == "success":
                stats["thumbnails_ok"] += 1

        # 5. Photometry grouped by instrument
        phot_by_inst: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for pt in rec.get("photometry") or []:
            if not isinstance(pt, dict):
                continue
            iname = pt.get("instrument_name")
            band = pt.get("filter")
            if not iname or not band or iname not in inst_map:
                continue
            _, allowed_bands = inst_map[iname]
            if allowed_bands and band not in allowed_bands:
                continue
            if pt.get("mjd") is None:
                continue
            # Require either (mag + magerr) or limiting_mag
            has_det = pt.get("mag") is not None and pt.get("magerr") is not None
            has_lim = pt.get("limiting_mag") is not None
            if not has_det and not has_lim:
                continue
            phot_by_inst[iname].append(pt)

        for iname, pts in phot_by_inst.items():
            inst_id, _ = inst_map[iname]
            phot_payload = {
                "obj_id": obj_id,
                "instrument_id": inst_id,
                "group_ids": [group_id],
                "mjd": [p["mjd"] for p in pts],
                "mag": [p.get("mag") for p in pts],
                "magerr": [p.get("magerr") for p in pts],
                "limiting_mag": [p.get("limiting_mag") for p in pts],
                "magsys": [p.get("magsys") or "ab" for p in pts],
                "filter": [p["filter"] for p in pts],
                "origin": [p.get("origin") or "fritz-demo" for p in pts],
            }
            res_p = api_request(session, args.base_url, "POST", "/api/photometry", phot_payload, allow_error=True)
            if res_p.get("status") == "success":
                stats["photometry_batches_ok"] += 1
            else:
                stats["photometry_batches_err"] += 1

        # 6. Annotations
        for ann in rec.get("annotations") or []:
            if not isinstance(ann, dict):
                continue
            origin = ann.get("origin")
            data = ann.get("data")
            if not origin or not isinstance(data, dict) or not data:
                continue
            if not args.include_gcn_annotations and str(origin).lower() == "gcn-crossmatch":
                stats["gcn_annotations_skipped"] += 1
                continue
            res_a = api_request(
                session,
                args.base_url,
                "POST",
                f"/api/sources/{obj_id}/annotations",
                {"origin": str(origin), "data": data, "group_ids": [group_id]},
                allow_error=True,
            )
            if res_a.get("status") == "success":
                stats["annotations_ok"] += 1

        # 7. Classifications
        if taxonomy_id is not None:
            for cl in rec.get("classifications") or []:
                if not isinstance(cl, dict) or not cl.get("classification"):
                    continue
                prob = cl.get("probability")
                prob_val = float(prob) if isinstance(prob, (int, float)) else 1.0
                res_cl = api_request(
                    session,
                    args.base_url,
                    "POST",
                    "/api/classification",
                    {
                        "obj_id": obj_id,
                        "classification": str(cl["classification"]),
                        "taxonomy_id": taxonomy_id,
                        "probability": max(0.0, min(1.0, prob_val)),
                        "ml": bool(cl.get("ml", False)),
                        "group_ids": [group_id],
                    },
                    allow_error=True,
                )
                if res_cl.get("status") == "success":
                    stats["classifications_ok"] += 1

        # 8. Optional ground-truth comments
        if args.import_ground_truth:
            for cm in (rec.get("ground_truth") or {}).get("comments") or []:
                text = cm.get("text") if isinstance(cm, dict) else None
                if text:
                    res_cm = api_request(
                        session,
                        args.base_url,
                        "POST",
                        f"/api/sources/{obj_id}/comments",
                        {"text": f"[GT] {text}", "group_ids": [group_id]},
                        allow_error=True,
                    )
                    if res_cm.get("status") == "success":
                        stats["gt_comments_ok"] += 1

        if idx % 5 == 0 or idx == len(records):
            print(f"  Progress: {idx}/{len(records)} processed...")

    print("\n=== REDACTED LOCAL INJECTION SUMMARY ===")
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
