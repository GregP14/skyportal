#!/usr/bin/env python3
"""Export real SkyPortal candidates or sources into an offline benchmark dataset.

Supports querying `/api/candidates` (including saved candidates via
`--saved-status savedToAnySelected` to get confirmed sources with new/ref/sub
cutouts) and `/api/sources`, downloads cutout thumbnails, collects photometry,
broker scores (drb), and auto-annotations, and strictly separates public alerts
from private streams (such as GRAMMA / ZTF partnership data).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

REQUIRED_THUMBNAIL_TYPES = ("new", "ref", "sub")
DEFAULT_PRIVATE_KEYWORDS = (
    "gramma",
    "private",
    "ztf-private",
    "partnership",
    "caltech",
)


def build_http_session(token: str, timeout: float = 30.0) -> requests.Session:
    """Create a resilient HTTP session with automatic retries on transient errors."""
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
            "User-Agent": "skyportal-ai-scanning-benchmark/1.4",
        }
    )
    session.request_timeout = timeout  # type: ignore[attr-defined]
    return session


def api_get(
    session: requests.Session,
    base_url: str,
    endpoint: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Perform an authenticated GET request against the SkyPortal API."""
    url = urljoin(base_url.rstrip("/") + "/", endpoint.lstrip("/"))
    timeout = getattr(session, "request_timeout", 30.0)
    response = session.get(url, params=params, timeout=timeout)
    if response.status_code >= 400:
        detail = response.text[:300]
        raise requests.HTTPError(
            f"{response.status_code} Client/Server Error for {response.url}: {detail}",
            response=response,
        )
    payload = response.json()
    if isinstance(payload, dict) and payload.get("status") == "error":
        raise RuntimeError(f"SkyPortal API error on {endpoint}: {payload.get('message')}")
    return payload


def list_accessible_groups(session: requests.Session, base_url: str) -> list[dict[str, Any]]:
    """Fetch user-accessible groups from SkyPortal."""
    try:
        resp = api_get(session, base_url, "/api/groups")
        data = resp.get("data", {})
        if isinstance(data, dict):
            return data.get("user_groups") or data.get("all_groups") or []
    except Exception as exc:
        print(f"  [warn] Could not fetch groups: {exc}", file=sys.stderr)
    return []


def classify_privacy(
    record_data: dict[str, Any],
    photometry: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    private_keywords: tuple[str, ...],
) -> tuple[str, list[str]]:
    """Determine whether an object contains private data (e.g., GRAMMA / ZTF private)."""
    reasons: list[str] = []
    keywords = tuple(k.lower() for k in private_keywords)

    def _matches_keyword(text: str | None) -> str | None:
        if not text:
            return None
        lowered = text.lower()
        for kw in keywords:
            if kw in lowered:
                return kw
        return None

    for filt in record_data.get("passed_filters") or []:
        name = filt.get("name") if isinstance(filt, dict) else str(filt)
        if _matches_keyword(name):
            reasons.append(f"passed_filter:{name}")

    for grp in record_data.get("saved_groups") or record_data.get("groups") or []:
        name = grp.get("name") if isinstance(grp, dict) else str(grp)
        if _matches_keyword(name):
            reasons.append(f"saved_group:{name}")

    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        origin = ann.get("origin")
        if _matches_keyword(origin):
            reasons.append(f"annotation_origin:{origin}")
        for grp in ann.get("groups") or []:
            gname = grp.get("name") if isinstance(grp, dict) else str(grp)
            if _matches_keyword(gname):
                reasons.append(f"annotation_group:{gname}")

    for point in photometry:
        if not isinstance(point, dict):
            continue
        for field in ("origin", "instrument_name"):
            val = point.get(field)
            if _matches_keyword(val):
                reasons.append(f"photometry_{field}:{val}")
        for grp in point.get("groups") or []:
            gname = grp.get("name") if isinstance(grp, dict) else str(grp)
            if _matches_keyword(gname):
                reasons.append(f"photometry_group:{gname}")

    unique_reasons = list(dict.fromkeys(reasons))
    return ("private" if unique_reasons else "public"), unique_reasons


def resolve_thumbnail_url(base_url: str, public_url: str) -> tuple[str, bool]:
    """Resolve a thumbnail URL and indicate whether it points to the SkyPortal host."""
    base_parsed = urlparse(base_url)
    thumb_parsed = urlparse(public_url)
    if not thumb_parsed.scheme:
        resolved = urljoin(base_url.rstrip("/") + "/", public_url.lstrip("/"))
        return resolved, True
    same_host = thumb_parsed.netloc == base_parsed.netloc
    return public_url, same_host


def download_thumbnail(
    session: requests.Session,
    base_url: str,
    public_url: str,
    destination: Path,
) -> bool:
    """Download a thumbnail PNG to disk without leaking auth headers to external hosts."""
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
    except requests.RequestException as exc:
        print(f"  [warn] Failed to download thumbnail {resolved_url}: {exc}", file=sys.stderr)
        return False


def fetch_object_details(
    session: requests.Session,
    base_url: str,
    obj_id: str,
    summary: dict[str, Any],
    is_confirmed_source: bool,
) -> dict[str, Any]:
    """Enrich a candidate or source summary with thumbnails, photometry, and annotations."""
    detail: dict[str, Any] = dict(summary)
    if is_confirmed_source:
        detail["is_source"] = True

    if not is_confirmed_source:
        try:
            cand_resp = api_get(session, base_url, f"/api/candidates/{obj_id}")
            cand_data = cand_resp.get("data")
            if isinstance(cand_data, dict):
                for key, val in cand_data.items():
                    if val is not None and not detail.get(key):
                        detail[key] = val
        except requests.RequestException as exc:
            print(f"  [warn] /api/candidates/{obj_id} failed: {exc}", file=sys.stderr)

    if (
        is_confirmed_source
        or detail.get("is_source")
        or not detail.get("thumbnails")
        or not detail.get("annotations")
    ):
        try:
            src_resp = api_get(
                session,
                base_url,
                f"/api/sources/{obj_id}",
                params={"includeThumbnails": "true", "includePhotometry": "true"},
            )
            src_data = src_resp.get("data")
            if isinstance(src_data, dict):
                for key, val in src_data.items():
                    if val is not None and not detail.get(key):
                        detail[key] = val
                detail["is_source"] = True
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 404:
                print(f"  [warn] /api/sources/{obj_id} failed: {exc}", file=sys.stderr)

    if not detail.get("photometry"):
        try:
            phot_resp = api_get(session, base_url, f"/api/sources/{obj_id}/photometry")
            phot_data = phot_resp.get("data")
            if isinstance(phot_data, list):
                detail["photometry"] = phot_data
        except requests.RequestException:
            pass

    return detail


def fetch_page(
    session: requests.Session,
    base_url: str,
    endpoint: str,
    page: int,
    per_page: int,
    saved_status: str,
    group_ids: str | None,
    list_name: str | None,
    start_date: str | None,
    end_date: str | None,
) -> list[dict[str, Any]]:
    """Fetch a single page from `/api/candidates` or `/api/sources`."""
    api_path = "/api/sources" if endpoint == "sources" else "/api/candidates"
    params: dict[str, Any] = {
        "pageNumber": page,
        "numPerPage": per_page,
    }
    if endpoint == "sources":
        params["includeThumbnails"] = "true"
    else:
        params["savedStatus"] = saved_status
        if list_name:
            params["listName"] = list_name
    if group_ids:
        params["group_ids" if endpoint == "sources" else "groupIDs"] = group_ids
    if start_date:
        params["startDate"] = start_date
    if end_date:
        params["endDate"] = end_date

    payload = api_get(session, base_url, api_path, params=params)
    data = payload.get("data", {})
    if isinstance(data, dict):
        return data.get("sources" if endpoint == "sources" else "candidates", [])
    if isinstance(data, list):
        return data
    return []


def export_dataset(args: argparse.Namespace) -> None:
    """Main export workflow."""
    token = args.token or os.environ.get("SKYPORTAL_TOKEN")
    if not token:
        raise SystemExit(
            "Error: Missing SkyPortal API token. Pass --token or set SKYPORTAL_TOKEN."
        )

    base_url = (args.base_url or os.environ.get("SKYPORTAL_URL") or "https://fritz.science").rstrip("/")
    session = build_http_session(token=token, timeout=args.timeout)

    if args.list_groups:
        groups = list_accessible_groups(session, base_url)
        print(f"Accessible groups on {base_url} ({len(groups)}):")
        for grp in groups:
            print(f"  - id={grp.get('id')} | name={grp.get('name')}")
        return

    output_dir = Path(args.output_dir).resolve()
    private_keywords = tuple(
        kw.strip() for kw in args.private_keywords.split(",") if kw.strip()
    )
    min_thumbs = 3 if args.require_all_thumbnails else max(0, args.min_thumbnails)
    is_confirmed_source = args.endpoint == "sources" or args.saved_status in (
        "savedToAllSelected",
        "savedToAnySelected",
    )
    group_ids = args.group_ids

    print(
        f"Connecting to {base_url} (endpoint={args.endpoint}, savedStatus={args.saved_status}, "
        f"privacy_only={args.privacy_only}, target_limit={args.limit})..."
    )
    print(f"Target directory: {output_dir}")

    manifests: dict[str, list[dict[str, Any]]] = {"public": [], "private": []}
    total_exported = 0
    total_inspected = 0
    skipped_thumbs = 0
    skipped_privacy = 0

    per_page = min(100, max(25, args.limit * 2))
    for page in range(1, args.max_pages + 1):
        if total_exported >= args.limit:
            break

        try:
            batch = fetch_page(
                session=session,
                base_url=base_url,
                endpoint=args.endpoint,
                page=page,
                per_page=per_page,
                saved_status=args.saved_status,
                group_ids=group_ids,
                list_name=args.list_name,
                start_date=args.start_date,
                end_date=args.end_date,
            )
        except requests.HTTPError as exc:
            if (
                page == 1
                and not group_ids
                and args.endpoint == "candidates"
                and exc.response is not None
                and exc.response.status_code == 400
            ):
                groups = list_accessible_groups(session, base_url)
                ids = [str(g["id"]) for g in groups if g.get("id") is not None]
                if ids:
                    group_ids = ",".join(ids)
                    print(f"  Retrying with accessible groupIDs={group_ids}...")
                    batch = fetch_page(
                        session=session,
                        base_url=base_url,
                        endpoint=args.endpoint,
                        page=page,
                        per_page=per_page,
                        saved_status=args.saved_status,
                        group_ids=group_ids,
                        list_name=args.list_name,
                        start_date=args.start_date,
                        end_date=args.end_date,
                    )
                else:
                    raise
            else:
                raise

        if not batch:
            break

        print(f"  Scanning page {page}/{args.max_pages} ({len(batch)} items)...")
        for summary in batch:
            if total_exported >= args.limit:
                break

            obj_id = summary.get("id")
            if not obj_id:
                continue
            total_inspected += 1
            
            # Fast pre-check on summary metadata before making extra API calls
            pre_level, _ = classify_privacy(summary, [], [], private_keywords)
            if args.privacy_only != "all" and pre_level != args.privacy_only:
                skipped_privacy += 1
                continue
            
            detail = fetch_object_details(
                session, base_url, obj_id, summary, is_confirmed_source=is_confirmed_source
            )
            photometry = detail.get("photometry") or []
            annotations = detail.get("annotations") or []
            privacy_level, privacy_reasons = classify_privacy(
                detail, photometry, annotations, private_keywords
            )

            if args.privacy_only != "all" and privacy_level != args.privacy_only:
                skipped_privacy += 1
                continue

            thumb_urls: dict[str, str] = {}
            for thumb in detail.get("thumbnails") or []:
                if not isinstance(thumb, dict):
                    continue
                t_type = str(thumb.get("type", "")).lower()
                p_url = thumb.get("public_url")
                if t_type in REQUIRED_THUMBNAIL_TYPES and p_url:
                    thumb_urls[t_type] = p_url

            if len(thumb_urls) < min_thumbs:
                skipped_thumbs += 1
                continue

            partition_dir = output_dir / privacy_level
            saved_thumbs: dict[str, str] = {}
            for t_type, p_url in thumb_urls.items():
                rel_path = Path("thumbnails") / obj_id / f"{t_type}.png"
                dest_path = partition_dir / rel_path
                if download_thumbnail(session, base_url, p_url, dest_path):
                    saved_thumbs[t_type] = rel_path.as_posix()

            if len(saved_thumbs) < min_thumbs:
                skipped_thumbs += 1
                continue

            raw_groups = detail.get("saved_groups") or detail.get("groups") or []
            saved_groups = [
                grp.get("name") if isinstance(grp, dict) else str(grp) for grp in raw_groups
            ]
            passed_filters = [
                filt.get("name") if isinstance(filt, dict) else str(filt)
                for filt in (detail.get("passed_filters") or [])
            ]

            record = {
                "obj_id": obj_id,
                "ra": detail.get("ra"),
                "dec": detail.get("dec"),
                "drb": detail.get("score"),
                "photometry": photometry,
                "annotations": annotations,
                "passed_filters": passed_filters,
                "thumbnails": saved_thumbs,
                "ground_truth": {
                    "is_source": bool(detail.get("is_source") or is_confirmed_source),
                    "saved_groups": saved_groups,
                    "classifications": detail.get("classifications") or [],
                    "queried_endpoint": args.endpoint,
                    "queried_saved_status": args.saved_status,
                    "queried_list_name": args.list_name,
                },
                "privacy": {
                    "level": privacy_level,
                    "reasons": privacy_reasons,
                },
            }
            manifests[privacy_level].append(record)
            total_exported += 1

            if total_exported % 10 == 0 or total_exported == args.limit:
                print(
                    f"  Exported {total_exported}/{args.limit} (inspected={total_inspected}, "
                    f"public={len(manifests['public'])}, private={len(manifests['private'])})"
                )
            if args.sleep > 0:
                time.sleep(args.sleep)

        if len(batch) < per_page:
            break

    for level, records in manifests.items():
        if not records:
            continue
        level_dir = output_dir / level
        level_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = level_dir / "manifest.jsonl"
        mode = "a" if args.append else "w"
        with manifest_path.open(mode, encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} {level} records to {manifest_path}")

    print(
        f"Done: exported={total_exported}, inspected={total_inspected}, "
        f"skipped_thumbs={skipped_thumbs}, skipped_privacy={skipped_privacy}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export real candidates or sources from SkyPortal for offline scanning benchmarks."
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
    parser.add_argument(
        "--list-groups",
        action="store_true",
        help="List accessible SkyPortal groups and exit.",
    )
    parser.add_argument(
        "--endpoint",
        default="candidates",
        choices=("candidates", "sources"),
        help="Query /api/candidates (recommended) or /api/sources.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/benchmark_dataset",
        help="Target directory for exported manifests and thumbnails.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Number of valid items to export (default: 30).",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=20,
        help="Maximum API pages to scan before stopping (default: 20).",
    )
    parser.add_argument(
        "--saved-status",
        default="all",
        choices=(
            "all",
            "savedToAllSelected",
            "savedToAnySelected",
            "notSavedToAnySelected",
            "notSavedToAllSelected",
        ),
        help="Filter /api/candidates by saved status.",
    )
    parser.add_argument(
        "--privacy-only",
        default="all",
        choices=("all", "public", "private"),
        help="Export only 'public', only 'private', or 'all' items (default: all).",
    )
    parser.add_argument(
        "--group-ids",
        default=None,
        help="Optional comma-separated SkyPortal group IDs.",
    )
    parser.add_argument(
        "--list-name",
        default=None,
        help="Optional user candidate list name (e.g., 'rejected' or 'favorites').",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Optional ISO start date filter.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Optional ISO end date filter.",
    )
    parser.add_argument(
        "--private-keywords",
        default=",".join(DEFAULT_PRIVATE_KEYWORDS),
        help="Comma-separated case-insensitive keywords marking private streams/filters.",
    )
    parser.add_argument(
        "--min-thumbnails",
        type=int,
        default=3,
        help="Minimum number of cutout thumbnails (new/ref/sub) required (default: 3).",
    )
    parser.add_argument(
        "--require-all-thumbnails",
        action="store_true",
        help="Shortcut for --min-thumbnails 3 (require new, ref, and sub).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to existing manifest.jsonl instead of overwriting.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.1,
        help="Delay in seconds between API requests (default: 0.1).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds (default: 30).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    export_dataset(parse_args())