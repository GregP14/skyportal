#!/usr/bin/env python3
"""Extract complete Fritz/SkyPortal candidate data listed in a Report.json file.

Fetches thumbnails (including dr8/ps1/ls/sdss), photometry (+ altdata), photstats,
passed filters, classifications, annotations, spectra, host/redshift/galaxies,
astrometry (gal_lat/ebv), color_magnitude, GCN crossmatches/notes, analyses,
and human ground truth (comments + tags). Terminal output is strictly redacted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

THUMBNAIL_TYPES = ("new", "ref", "sub", "dr8", "ps1", "ls", "sdss", "sm")
REQUIRED_CUTOUTS = ("new", "ref", "sub")
KNOWN_KN_TAGS = ("icare", "keepaneye", "noticare")


def build_http_session(token: str, timeout: float = 30.0) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(
        {
            "Authorization": f"token {token}",
            "Accept": "application/json",
            "User-Agent": "skyportal-kilonova-report-exporter/2.0",
        }
    )
    session.request_timeout = timeout  # type: ignore[attr-defined]
    return session


def redact_text(text: str, obj_id: str) -> str:
    return text.replace(obj_id, "<REDACTED_ID>") if obj_id else text


def api_get(
    session: requests.Session,
    base_url: str,
    endpoint: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = urljoin(base_url.rstrip("/") + "/", endpoint.lstrip("/"))
    timeout = getattr(session, "request_timeout", 30.0)
    response = session.get(url, params=params, timeout=timeout)
    if response.status_code >= 400:
        detail = response.text[:250]
        raise requests.HTTPError(
            f"{response.status_code} error on {endpoint}: {detail}",
            response=response,
        )
    payload = response.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        raise RuntimeError(f"SkyPortal API error on {endpoint}: {payload.get('message')}")
    return payload


def load_report_items(report_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        items = raw["items"]
    elif isinstance(raw, list):
        items = [{"obj_id": x, "data": {}} if isinstance(x, str) else x for x in raw]
    else:
        raise ValueError("Unsupported report JSON format (expected dict with 'items' or list).")

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        obj_id = item.get("obj_id") or item.get("id")
        if not obj_id or obj_id in seen:
            continue
        seen.add(obj_id)
        deduped.append(
            {
                "obj_id": str(obj_id),
                "report_data": item.get("data") if isinstance(item.get("data"), dict) else {},
                "report_modified": item.get("modified"),
            }
        )
    return deduped


def select_items(items: list[dict[str, Any]], limit: int, sampling: str) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(items):
        return items
    if sampling == "first":
        return items[:limit]
    step = (len(items) - 1) / max(1, limit - 1)
    indices = sorted({round(i * step) for i in range(limit)})
    return [items[idx] for idx in indices]


def resolve_thumbnail_url(base_url: str, public_url: str) -> tuple[str, bool]:
    base_parsed = urlparse(base_url)
    thumb_parsed = urlparse(public_url)
    if not thumb_parsed.scheme:
        return urljoin(base_url.rstrip("/") + "/", public_url.lstrip("/")), True
    return public_url, (thumb_parsed.netloc == base_parsed.netloc)


def download_thumbnail(
    session: requests.Session,
    base_url: str,
    public_url: str,
    destination: Path,
) -> bool:
    resolved_url, is_internal = resolve_thumbnail_url(base_url, public_url)
    timeout = getattr(session, "request_timeout", 30.0)
    try:
        resp = (
            session.get(resolved_url, timeout=timeout)
            if is_internal
            else requests.get(resolved_url, timeout=timeout)
        )
        resp.raise_for_status()
        if not resp.content:
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(resp.content)
        return True
    except requests.RequestException:
        return False


def normalize_tag_names(raw_tags: Any) -> list[str]:
    names: list[str] = []
    if not isinstance(raw_tags, list):
        return names
    for tag in raw_tags:
        if isinstance(tag, str):
            names.append(tag)
        elif isinstance(tag, dict):
            opt = tag.get("objtagoption")
            if isinstance(opt, dict) and opt.get("name"):
                names.append(str(opt["name"]))
            elif tag.get("name"):
                names.append(str(tag["name"]))
            elif tag.get("text"):
                names.append(str(tag["text"]))
    return list(dict.fromkeys(names))


def fetch_full_object(
    session: requests.Session,
    base_url: str,
    obj_id: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    source_data: dict[str, Any] = {}
    cand_data: dict[str, Any] = {}

    # 1. Source endpoint with all relevant include* flags
    source_params = {
        "includeThumbnails": "true",
        "includePhotometry": "true",
        "includeComments": "true",
        "includeTags": "true",
        "includeHosts": "true",
        "includeDetectionStats": "true",
        "includeColorMagnitude": "true",
        "includeGCNCrossmatches": "true",
        "includeGCNNotes": "true",
        "includeAssociatedObjs": "true",
        "includeAnalyses": "true",
        "includeCandidates": "true",
        "includeSpectrumExists": "true",
    }
    try:
        resp = api_get(session, base_url, f"/api/sources/{obj_id}", params=source_params)
        if isinstance(resp.get("data"), dict):
            source_data = resp["data"]
    except requests.HTTPError as exc:
        if exc.response is None or exc.response.status_code != 404:
            print(f"  [warn] /api/sources failed: {redact_text(str(exc), obj_id)}", file=sys.stderr)

    # 2. Candidate endpoint (passed_filters, passing_alert_id, drb score, tags, photstats)
    try:
        resp = api_get(
            session,
            base_url,
            f"/api/candidates/{obj_id}",
            params={"includeComments": "true"},
        )
        if isinstance(resp.get("data"), dict):
            cand_data = resp["data"]
    except requests.HTTPError as exc:
        if exc.response is None or exc.response.status_code != 404:
            print(f"  [warn] /api/candidates failed: {redact_text(str(exc), obj_id)}", file=sys.stderr)

    # 3. Dedicated fallback endpoints when lists are absent
    fallback_endpoints = (
        ("photometry", f"/api/sources/{obj_id}/photometry"),
        ("photstats", f"/api/sources/{obj_id}/phot_stat"),
        ("comments", f"/api/sources/{obj_id}/comments"),
        ("annotations", f"/api/sources/{obj_id}/annotations"),
        ("classifications", f"/api/sources/{obj_id}/classifications"),
    )
    for field, endpoint in fallback_endpoints:
        if not source_data.get(field) and not cand_data.get(field):
            try:
                fb = api_get(session, base_url, endpoint)
                data = fb.get("data")
                if isinstance(data, list) and data:
                    source_data[field] = data
                elif isinstance(data, dict) and data:
                    source_data[field] = [data]
            except requests.RequestException:
                pass

    # 4. Spectra metadata if spectrum exists or not yet populated
    if not source_data.get("spectra") and source_data.get("spectrum_exists"):
        try:
            sp = api_get(session, base_url, f"/api/sources/{obj_id}/spectra")
            sp_data = sp.get("data")
            if isinstance(sp_data, dict) and isinstance(sp_data.get("spectra"), list):
                source_data["spectra"] = sp_data["spectra"]
            elif isinstance(sp_data, list):
                source_data["spectra"] = sp_data
        except requests.RequestException:
            pass

    return source_data, cand_data


def merge_record(
    item: dict[str, Any],
    source_data: dict[str, Any],
    cand_data: dict[str, Any],
    saved_thumbs: dict[str, str],
) -> dict[str, Any]:
    def pick(*keys: str) -> Any:
        for k in keys:
            if source_data.get(k) not in (None, "", [], {}):
                return source_data[k]
            if cand_data.get(k) not in (None, "", [], {}):
                return cand_data[k]
        return None

    raw_passed = cand_data.get("passed_filters") or source_data.get("passed_filters") or []
    passed_filters = []
    for filt in raw_passed:
        if isinstance(filt, dict):
            passed_filters.append(
                {
                    "id": filt.get("id"),
                    "name": filt.get("name"),
                    "group_id": filt.get("group_id"),
                }
            )
        else:
            passed_filters.append({"name": str(filt)})

    raw_groups = source_data.get("groups") or cand_data.get("saved_groups") or []
    saved_groups = [
        {"id": g.get("id"), "name": g.get("name")} if isinstance(g, dict) else {"name": str(g)}
        for g in raw_groups
    ]

    comments = source_data.get("comments") or cand_data.get("comments") or []
    tags_raw = source_data.get("tags") or cand_data.get("tags") or []
    tag_names = normalize_tag_names(tags_raw)

    # Trim raw flux arrays in spectra to keep manifest compact while retaining metadata
    spectra_clean = []
    for sp in (pick("spectra") or []):
        if isinstance(sp, dict):
            spectra_clean.append(
                {k: v for k, v in sp.items() if k not in ("wavelengths", "fluxes", "errors")}
            )

    return {
        "obj_id": item["obj_id"],
        "ra": pick("ra"),
        "dec": pick("dec"),
        "gal_lon": pick("gal_lon"),
        "gal_lat": pick("gal_lat"),
        "ebv": pick("ebv"),
        "dm": pick("dm"),
        "luminosity_distance": pick("luminosity_distance"),
        "angular_diameter_distance": pick("angular_diameter_distance"),
        "redshift": pick("redshift"),
        "redshift_error": pick("redshift_error"),
        "redshift_origin": pick("redshift_origin"),
        "redshift_history": pick("redshift_history") or [],
        "tns_name": pick("tns_name"),
        "tns_info": pick("tns_info"),
        "mpc_name": pick("mpc_name"),
        "score": pick("score"),
        "origin": pick("origin"),
        "alias": pick("alias") or [],
        "altdata": pick("altdata"),
        "host_id": pick("host_id"),
        "host": pick("host"),
        "host_distance": pick("host_distance"),
        "host_offset": pick("host_offset"),
        "galaxies": pick("galaxies") or [],
        "color_magnitude": pick("color_magnitude") or [],
        "gcn_crossmatch": pick("gcn_crossmatch") or [],
        "gcn_notes": pick("gcn_notes") or [],
        "associated_objs": pick("associated_objs") or [],
        "analyses": pick("analyses") or [],
        "passed_filters": passed_filters,
        "candidates": pick("candidates") or [],
        "saved_groups": saved_groups,
        "photometry": pick("photometry") or [],
        "photstats": pick("photstats") or [],
        "classifications": pick("classifications") or [],
        "annotations": pick("annotations") or [],
        "spectra": spectra_clean,
        "thumbnails": saved_thumbs,
        "ground_truth": {
            "comments": comments,
            "tags": tag_names,
            "tags_raw": tags_raw,
        },
        "report_data": item["report_data"],
        "report_modified": item["report_modified"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export complete Fritz candidate data listed in a Report.json file."
    )
    parser.add_argument("--report", required=True, help="Path to Report.json.")
    parser.add_argument(
        "--output-dir",
        default="data/benchmark_dataset/fritz_kilonova",
        help="Target directory (must be gitignored).",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("SKYPORTAL_URL", "https://fritz.science"),
        help="SkyPortal/Fritz URL.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Fritz API token (defaults to FRITZ_TOKEN or SKYPORTAL_TOKEN env var).",
    )
    parser.add_argument("--limit", type=int, default=30, help="Number of objects to export.")
    parser.add_argument(
        "--sampling",
        choices=("evenly", "first"),
        default="evenly",
        help="How to pick --limit items from the report.",
    )
    parser.add_argument("--sleep", type=float, default=0.15, help="Delay between objects (s).")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout (s).")
    args = parser.parse_args()

    token = args.token or os.environ.get("FRITZ_TOKEN") or os.environ.get("SKYPORTAL_TOKEN")
    if not token:
        raise SystemExit("Error: missing API token (set FRITZ_TOKEN or pass --token).")

    report_path = Path(args.report).expanduser().resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_items = load_report_items(report_path)
    selected = select_items(all_items, args.limit, args.sampling)
    print(
        f"Loaded {len(all_items)} unique items from report -> exporting {len(selected)} "
        f"(sampling={args.sampling}) from {args.base_url}..."
    )

    session = build_http_session(token=token, timeout=args.timeout)
    records: list[dict[str, Any]] = []
    errors = 0

    stats = Counter()
    kn_tag_counts = Counter()
    photstat_keys: set[str] = set()
    annotation_data_keys = Counter()
    phot_altdata_keys = Counter()
    obj_altdata_keys = Counter()
    phot_instruments = Counter()
    thumb_type_counts = Counter()

    for idx, item in enumerate(selected, start=1):
        obj_id = item["obj_id"]
        try:
            source_data, cand_data = fetch_full_object(session, args.base_url, obj_id)
            if not source_data and not cand_data:
                errors += 1
                continue

            thumb_urls: dict[str, str] = {}
            for container in (source_data, cand_data):
                for thumb in container.get("thumbnails") or []:
                    if not isinstance(thumb, dict):
                        continue
                    t_type = str(thumb.get("type", "")).lower()
                    p_url = thumb.get("public_url")
                    if t_type in THUMBNAIL_TYPES and p_url and t_type not in thumb_urls:
                        thumb_urls[t_type] = p_url

            saved_thumbs: dict[str, str] = {}
            for t_type, p_url in thumb_urls.items():
                rel_path = Path("thumbnails") / obj_id / f"{t_type}.png"
                if download_thumbnail(session, args.base_url, p_url, output_dir / rel_path):
                    saved_thumbs[t_type] = rel_path.as_posix()
                    thumb_type_counts[t_type] += 1

            rec = merge_record(item, source_data, cand_data, saved_thumbs)
            records.append(rec)

            # Aggregate strictly redacted statistics
            stats["exported"] += 1
            if all(t in saved_thumbs for t in REQUIRED_CUTOUTS):
                stats["has_all_3_cutouts"] += 1
            if rec["photometry"]:
                stats["has_photometry"] += 1
                has_phot_alt = False
                for pt in rec["photometry"]:
                    if isinstance(pt, dict):
                        if pt.get("instrument_name"):
                            phot_instruments[str(pt["instrument_name"])] += 1
                        if isinstance(pt.get("altdata"), dict) and pt["altdata"]:
                            has_phot_alt = True
                            phot_altdata_keys.update(pt["altdata"].keys())
                if has_phot_alt:
                    stats["has_photometry_altdata"] += 1
            if isinstance(rec["altdata"], dict) and rec["altdata"]:
                stats["has_obj_altdata"] += 1
                obj_altdata_keys.update(rec["altdata"].keys())
            if rec["photstats"]:
                stats["has_photstats"] += 1
                for ps in rec["photstats"]:
                    if isinstance(ps, dict):
                        photstat_keys.update(ps.keys())
            if rec["passed_filters"]:
                stats["has_passed_filters"] += 1
                if len(rec["passed_filters"]) > 1:
                    stats["has_multiple_passed_filters"] += 1
            if rec["classifications"]:
                stats["has_classifications"] += 1
            if rec["annotations"]:
                stats["has_annotations"] += 1
                for ann in rec["annotations"]:
                    if isinstance(ann, dict) and isinstance(ann.get("data"), dict):
                        annotation_data_keys.update(ann["data"].keys())
            if rec["ground_truth"]["comments"]:
                stats["has_comments"] += 1
            if rec["ground_truth"]["tags"]:
                stats["has_tags"] += 1
                for tname in rec["ground_truth"]["tags"]:
                    low = tname.strip().lower()
                    if low in KNOWN_KN_TAGS:
                        kn_tag_counts[low] += 1
                    else:
                        kn_tag_counts["other_tag"] += 1
            if rec["redshift"] is not None or rec["host"] or rec["galaxies"] or rec["report_data"].get("host_redshift") is not None:
                stats["has_host_or_redshift"] += 1
            if rec["gal_lat"] is not None:
                stats["has_gal_lat_ebv"] += 1
            if rec["color_magnitude"]:
                stats["has_color_magnitude"] += 1
            if rec["gcn_crossmatch"] or rec["gcn_notes"]:
                stats["has_gcn"] += 1
            if rec["tns_info"]:
                stats["has_tns_info"] += 1
            if rec["spectra"]:
                stats["has_spectra"] += 1
            if rec["analyses"]:
                stats["has_analyses"] += 1

        except Exception as exc:
            errors += 1
            print(f"  [error] item #{idx} failed: {redact_text(str(exc), obj_id)}", file=sys.stderr)

        if idx % 5 == 0 or idx == len(selected):
            print(f"  Progress: {idx}/{len(selected)} processed (exported={len(records)}, errors={errors})")
        if args.sleep > 0:
            time.sleep(args.sleep)

    manifest_path = output_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "requested": len(selected),
        "exported": stats["exported"],
        "errors": errors,
        "coverage": {
            "has_all_3_cutouts_new_ref_sub": stats["has_all_3_cutouts"],
            "has_photometry": stats["has_photometry"],
            "has_photometry_altdata": stats["has_photometry_altdata"],
            "has_photstats": stats["has_photstats"],
            "has_passed_filters": stats["has_passed_filters"],
            "has_multiple_passed_filters": stats["has_multiple_passed_filters"],
            "has_classifications": stats["has_classifications"],
            "has_annotations": stats["has_annotations"],
            "has_comments": stats["has_comments"],
            "has_tags": stats["has_tags"],
            "has_host_or_redshift": stats["has_host_or_redshift"],
            "has_gal_lat_ebv": stats["has_gal_lat_ebv"],
            "has_color_magnitude": stats["has_color_magnitude"],
            "has_gcn": stats["has_gcn"],
            "has_tns_info": stats["has_tns_info"],
            "has_spectra": stats["has_spectra"],
            "has_analyses": stats["has_analyses"],
            "has_obj_altdata": stats["has_obj_altdata"],
        },
        "thumbnails_downloaded_by_type": dict(thumb_type_counts),
        "known_kn_tags_counts": dict(kn_tag_counts),
        "photometry_points_by_instrument": dict(phot_instruments.most_common(10)),
        "photstats_schema_keys": sorted(photstat_keys),
        "top_photometry_altdata_keys": [k for k, _ in phot_altdata_keys.most_common(30)],
        "top_obj_altdata_keys": [k for k, _ in obj_altdata_keys.most_common(20)],
        "top_annotation_data_keys": [k for k, _ in annotation_data_keys.most_common(30)],
    }
    print("\n=== REDACTED EXPORT SUMMARY (safe to share) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
