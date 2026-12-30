"""Multimodal AI candidate scanning utilities for SkyPortal.

Loads cutout thumbnails (new, ref, sub), photometry light curves, auto-annotations,
and broker scores (drb), queries a vision-language model (local for private streams
such as GRAMMA/ZTF partnership, or remote OpenAI-compatible endpoints such as NRP
for public alerts), and computes a deterministic quality score and action recommendation.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

ALLOWED_DEFECTS = (
    "hot_pixel",
    "saturation",
    "cosmic_ray",
    "bad_subtraction",
    "misalignment",
)
REQUIRED_THUMBNAIL_TYPES = ("new", "ref", "sub")
CONTEXT_THUMBNAIL_TYPES = ("dr8", "ls", "ps1", "sdss", "sm")
ALL_SCAN_THUMBNAIL_TYPES = REQUIRED_THUMBNAIL_TYPES + CONTEXT_THUMBNAIL_TYPES
DEFAULT_PRIVATE_KEYWORDS = (
    "gramma",
    "private",
    "ztf-private",
    "partnership",
    "caltech",
)
DEFAULT_TRUSTED_PRIVATE_HOSTS = ("ellm.nrp-nautilus.io",)


class ScanError(Exception):
    """Base exception raised when candidate scanning fails."""


class PrivacyViolationError(ScanError):
    """Raised when private alert data would be sent to an untrusted external LLM endpoint."""


@dataclass(frozen=True)
class ScoringPolicy:
    """Configurable weights and decision thresholds for deterministic candidate scoring."""

    drb_weight: float = 0.5
    annotation_weight: float = 0.5
    image_weight: float = 0.5
    clean_base_score: float = 1.0
    unclean_base_score: float = 0.35
    defect_penalty: float = 0.10
    save_threshold: float = 0.75
    reject_threshold: float = 0.25
    renormalize_when_drb_missing: bool = True
    use_annotation_score_when_drb_missing: bool = True


@dataclass(frozen=True)
class LLMProviderConfig:
    """Connection settings for an OpenAI-compatible multimodal chat endpoint."""

    base_url: str
    api_key: str
    model: str
    local_base_url: str | None = None
    local_api_key: str = "ollama"
    local_model: str | None = None
    timeout: float = 360.0
    max_tokens: int = 4096
    thinking: bool = False
    temperature: float = 0.1
    trusted_private_hosts: tuple[str, ...] = DEFAULT_TRUSTED_PRIVATE_HOSTS


ModelCallable = Callable[[list[dict[str, Any]]], str]


def _get_field(item: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or dictionary key uniformly from ORM objects or dicts."""
    if isinstance(item, dict):
        return item.get(name, default)
    return getattr(item, name, default)


def is_local_url(url: str) -> bool:
    """Return True if the target URL points to localhost or a private RFC1918 network."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal"}:
        return True
    if host.startswith(("10.", "192.168.")) or host.endswith(".local"):
        return True
    if host.startswith("172."):
        parts = host.split(".")
        if len(parts) >= 2 and parts[1].isdigit() and 16 <= int(parts[1]) <= 31:
            return True
    return False


def is_trusted_private_url(
    url: str,
    trusted_hosts: tuple[str, ...] = DEFAULT_TRUSTED_PRIVATE_HOSTS,
) -> bool:
    """Return True if URL is local or an HTTPS trusted academic endpoint (e.g., NRP)."""
    if is_local_url(url):
        return True
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    allowed = {h.strip().lower() for h in trusted_hosts if h and h.strip()}
    return parsed.scheme == "https" and host in allowed


def detect_private_data(
    *,
    photometry: list[Any] | None = None,
    annotations: list[Any] | None = None,
    passed_filters: list[Any] | None = None,
    saved_groups: list[Any] | None = None,
    private_keywords: tuple[str, ...] = DEFAULT_PRIVATE_KEYWORDS,
) -> tuple[bool, list[str]]:
    """Check whether a candidate carries private stream metadata (e.g., GRAMMA / Caltech)."""
    reasons: list[str] = []
    keywords = tuple(k.lower() for k in private_keywords if k)

    def _check(text: Any, label: str) -> None:
        if not text:
            return
        s = str(text)
        lowered = s.lower()
        for kw in keywords:
            if kw in lowered:
                reasons.append(f"{label}:{s}")
                return

    for filt in passed_filters or []:
        _check(_get_field(filt, "name", filt), "passed_filter")

    for grp in saved_groups or []:
        _check(_get_field(grp, "name", grp), "saved_group")

    for ann in annotations or []:
        _check(_get_field(ann, "origin"), "annotation_origin")
        for grp in _get_field(ann, "groups") or []:
            _check(_get_field(grp, "name", grp), "annotation_group")

    for point in photometry or []:
        _check(_get_field(point, "origin"), "photometry_origin")
        _check(_get_field(point, "instrument_name"), "photometry_instrument")
        for grp in _get_field(point, "groups") or []:
            _check(_get_field(grp, "name", grp), "photometry_group")

    unique_reasons = list(dict.fromkeys(reasons))
    return bool(unique_reasons), unique_reasons


def load_llm_config(skyportal_cfg: dict[str, Any] | None = None) -> LLMProviderConfig:
    """Resolve VLM endpoint configuration from SkyPortal config and environment variables."""
    if skyportal_cfg is None:
        try:
            from baselayer.app.env import load_env

            _, skyportal_cfg = load_env()
        except Exception:
            skyportal_cfg = {}

    assistant_cfg = (skyportal_cfg or {}).get("app.assistant") or {}
    if not isinstance(assistant_cfg, dict):
        assistant_cfg = {}

    base_url = (
        os.environ.get("SCANNING_LLM_BASE_URL")
        or assistant_cfg.get("scanning_base_url")
        or assistant_cfg.get("base_url")
        or "https://ellm.nrp-nautilus.io/v1"
    )
    api_key = (
        os.environ.get("SCANNING_LLM_API_KEY")
        or os.environ.get("NRP_API_KEY")
        or assistant_cfg.get("scanning_api_key")
        or assistant_cfg.get("api_key")
        or ""
    )
    model = (
        os.environ.get("SCANNING_LLM_MODEL")
        or assistant_cfg.get("scanning_model")
        or assistant_cfg.get("model")
        or "vision"
    )
    raw_trusted = os.environ.get("SCANNING_TRUSTED_PRIVATE_HOSTS")
    if raw_trusted is not None:
        trusted_private_hosts = tuple(
            h.strip().lower() for h in raw_trusted.split(",") if h.strip()
        )
    elif isinstance(assistant_cfg.get("scanning_trusted_hosts"), (list, tuple)):
        trusted_private_hosts = tuple(
            str(h).strip().lower()
            for h in assistant_cfg["scanning_trusted_hosts"]
            if str(h).strip()
        )
    else:
        trusted_private_hosts = DEFAULT_TRUSTED_PRIVATE_HOSTS

    explicit_local_url = (
        os.environ.get("SCANNING_LOCAL_BASE_URL")
        or assistant_cfg.get("local_base_url")
    )
    use_base_for_private = not explicit_local_url and is_trusted_private_url(
        str(base_url), trusted_private_hosts
    )
    local_base_url = explicit_local_url or (base_url if use_base_for_private else None)
    explicit_local_key = (
        os.environ.get("SCANNING_LOCAL_API_KEY")
        or assistant_cfg.get("local_api_key")
    )
    if explicit_local_key:
        local_api_key = explicit_local_key
    elif use_base_for_private and not is_local_url(str(base_url)):
        local_api_key = api_key
    else:
        local_api_key = "ollama"
    local_model = (
        os.environ.get("SCANNING_LOCAL_MODEL")
        or assistant_cfg.get("local_model")
        or (model if use_base_for_private else None)
    )

    env_timeout = os.environ.get("SCANNING_LLM_TIMEOUT")
    if env_timeout not in (None, ""):
        raw_timeout = env_timeout
    elif assistant_cfg.get("scanning_timeout") is not None:
        raw_timeout = assistant_cfg["scanning_timeout"]
    elif assistant_cfg.get("request_timeout") is not None:
        raw_timeout = assistant_cfg["request_timeout"]
    else:
        raw_timeout = 360.0

    env_max_tokens = os.environ.get("SCANNING_LLM_MAX_TOKENS")
    if env_max_tokens not in (None, ""):
        raw_max_tokens = env_max_tokens
    elif assistant_cfg.get("scanning_max_tokens") is not None:
        raw_max_tokens = assistant_cfg["scanning_max_tokens"]
    else:
        raw_max_tokens = 4096

    env_thinking = os.environ.get("SCANNING_LLM_THINKING")
    if env_thinking not in (None, ""):
        thinking = env_thinking.strip().lower() in ("1", "true", "yes", "on")
    elif assistant_cfg.get("scanning_thinking") is not None:
        thinking = bool(assistant_cfg["scanning_thinking"])
    elif assistant_cfg.get("thinking") is not None:
        thinking = bool(assistant_cfg["thinking"])
    else:
        thinking = False

    return LLMProviderConfig(
        base_url=str(base_url).rstrip("/"),
        api_key=str(api_key),
        model=str(model),
        local_base_url=str(local_base_url).rstrip("/") if local_base_url else None,
        local_api_key=str(local_api_key),
        local_model=str(local_model) if local_model else None,
        timeout=float(raw_timeout),
        max_tokens=int(raw_max_tokens),
        thinking=thinking,
        trusted_private_hosts=trusted_private_hosts,
    )


def _encode_image_bytes_to_data_uri(raw_bytes: bytes) -> str:
    """Validate an image buffer with PIL and encode it as a PNG base64 data URI."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
            buf = io.BytesIO()
            rgb_img.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or unreadable image payload: {exc}") from exc


def build_triptych_data_uri(
    encoded_images: dict[str, str],
    *,
    tile_size: int = 112,
    header_height: int = 18,
    gap: int = 4,
) -> str:
    """Assemble (new, ref, sub) data URIs into a single labeled [NEW | REF | SUB] PNG."""
    n_tiles = len(REQUIRED_THUMBNAIL_TYPES)
    width = n_tiles * tile_size + (n_tiles + 1) * gap
    height = header_height + tile_size + gap

    canvas = Image.new("RGB", (width, height), color=(24, 28, 36))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, t_type in enumerate(REQUIRED_THUMBNAIL_TYPES):
        x0 = gap + idx * (tile_size + gap)
        y_tile = header_height
        data_uri = encoded_images.get(t_type)

        if data_uri and "," in data_uri:
            b64_payload = data_uri.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_payload)
            with Image.open(io.BytesIO(raw_bytes)) as tile_img:
                resized = tile_img.convert("RGB").resize(
                    (tile_size, tile_size), Image.Resampling.BILINEAR
                )
            canvas.paste(resized, (x0, y_tile))
            header_label = t_type.upper()
            header_color = (235, 240, 245)
        else:
            draw.rectangle(
                [x0, y_tile, x0 + tile_size - 1, y_tile + tile_size - 1],
                fill=(48, 56, 68),
                outline=(110, 120, 135),
            )
            draw.text(
                (x0 + 10, y_tile + (tile_size // 2) - 5),
                "MISSING",
                fill=(200, 208, 220),
                font=font,
            )
            header_label = f"{t_type.upper()} (MISS)"
            header_color = (245, 190, 90)

        draw.text((x0 + 2, 3), header_label, fill=header_color, font=font)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _fetch_remote_bytes(
    public_url: str,
    *,
    skyportal_base_url: str | None = None,
    skyportal_token: str | None = None,
    timeout: float = 15.0,
) -> bytes:
    """Download thumbnail bytes from a public or SkyPortal-relative URL."""
    parsed = urlparse(public_url)
    headers: dict[str, str] = {"User-Agent": "skyportal-candidate-scanning/1.0"}

    if not parsed.scheme:
        if not skyportal_base_url:
            raise ValueError(f"Relative thumbnail URL without base URL: {public_url}")
        resolved_url = urljoin(
            skyportal_base_url.rstrip("/") + "/", public_url.lstrip("/")
        )
        if skyportal_token:
            headers["Authorization"] = f"token {skyportal_token}"
    else:
        resolved_url = public_url
        if skyportal_base_url and skyportal_token:
            if urlparse(skyportal_base_url).netloc == parsed.netloc:
                headers["Authorization"] = f"token {skyportal_token}"

    response = requests.get(resolved_url, headers=headers, timeout=timeout)
    response.raise_for_status()
    if not response.content:
        raise ValueError(f"Empty HTTP body for thumbnail {resolved_url}")
    return response.content


def resolve_thumbnails(
    thumbnails: list[Any] | dict[str, Any] | None,
    *,
    base_dir: str | Path | None = None,
    skyportal_base_url: str | None = None,
    skyportal_token: str | None = None,
    timeout: float = 15.0,
) -> tuple[dict[str, str], list[str]]:
    """Load and base64-encode (new, ref, sub) thumbnails from disk, bytes, or public_url.

    Returns (encoded_data_uris_by_type, missing_thumbnail_types).
    Raises ValueError if none of the required thumbnails can be read.
    """
    candidates_by_type: dict[str, Any] = {}

    if isinstance(thumbnails, dict):
        for k, v in thumbnails.items():
            t_type = str(k).lower()
            if t_type in REQUIRED_THUMBNAIL_TYPES:
                candidates_by_type[t_type] = v
    elif isinstance(thumbnails, list):
        for item in thumbnails:
            t_type = str(_get_field(item, "type", "")).lower()
            if t_type in REQUIRED_THUMBNAIL_TYPES:
                candidates_by_type[t_type] = item

    encoded_images: dict[str, str] = {}
    missing_images: list[str] = []
    root = Path(base_dir) if base_dir else None

    for t_type in REQUIRED_THUMBNAIL_TYPES:
        entry = candidates_by_type.get(t_type)
        if entry is None:
            missing_images.append(t_type)
            continue

        raw_bytes: bytes | None = None

        if isinstance(entry, bytes):
            raw_bytes = entry
        elif isinstance(entry, (str, Path)):
            path_obj = Path(entry)
            if not path_obj.is_absolute() and root is not None:
                path_obj = root / path_obj
            if path_obj.is_file():
                raw_bytes = path_obj.read_bytes()
        else:
            direct_bytes = _get_field(entry, "bytes")
            if isinstance(direct_bytes, bytes):
                raw_bytes = direct_bytes

            if raw_bytes is None:
                file_uri = _get_field(entry, "file_uri") or _get_field(entry, "path")
                if file_uri:
                    path_obj = Path(str(file_uri))
                    if not path_obj.is_absolute() and root is not None:
                        path_obj = root / path_obj
                    if path_obj.is_file():
                        raw_bytes = path_obj.read_bytes()

            if raw_bytes is None:
                public_url = _get_field(entry, "public_url")
                if public_url:
                    try:
                        raw_bytes = _fetch_remote_bytes(
                            str(public_url),
                            skyportal_base_url=skyportal_base_url,
                            skyportal_token=skyportal_token,
                            timeout=timeout,
                        )
                    except Exception:
                        raw_bytes = None

        if raw_bytes is None:
            missing_images.append(t_type)
            continue

        try:
            encoded_images[t_type] = _encode_image_bytes_to_data_uri(raw_bytes)
        except ValueError:
            missing_images.append(t_type)

    if not encoded_images:
        raise ValueError(
            "No readable cutout thumbnails (new, ref, sub) found for candidate."
        )

    return encoded_images, missing_images


ACTIVE_KN_FILTERS = (
    "KN-PRODUCTION-ZTF",
    "KN-COLOR",
    "KN-COPY-ZTF",
    "KN-PRODUCTION-LSST",
)
ACTIVE_KN_FILTERS_LOWER = {f.lower() for f in ACTIVE_KN_FILTERS}


def _short_band_name(filt: str) -> str:
    low = filt.lower()
    for prefix_str in ("lsst", "ztf", "ps1", "sdss", "des", "bessell"):
        if low.startswith(prefix_str) and len(low) > len(prefix_str):
            return low[len(prefix_str) :]
    return low


def summarize_photometry(
    photometry: list[Any] | None,
    photstats: list[dict[str, Any]] | None = None,
    dm: float | None = None,
) -> str:
    """Build a rich astrophysical light-curve summary for kilonova vs contaminant triage.

    Combines raw photometry (detections + non-detection upper limits), PhotStat rates,
    per-band rise/decay slopes, multi-band color evolution, peak absolute magnitude,
    and a compact chronological timeline of key epochs.
    """
    if not photometry and not photstats:
        return "No photometry points available."

    # Each detection: (mjd, mag, magerr, filt, inst)
    detections: list[tuple[float, float, float | None, str, str]] = []
    # Each upper limit: (mjd, lim_mag, filt, inst)
    upper_limits: list[tuple[float, float, str, str]] = []

    for point in photometry or []:
        mjd = _get_field(point, "mjd")
        if mjd is None:
            jd = _get_field(point, "jd")
            if jd is not None:
                try:
                    mjd = float(jd) - 2400000.5
                except (TypeError, ValueError):
                    mjd = None
        if mjd is None:
            continue
        try:
            mjd_f = float(mjd)
        except (TypeError, ValueError):
            continue

        filt = str(_get_field(point, "filter") or "unknown")
        inst = str(_get_field(point, "instrument_name") or _get_field(point, "origin") or "")
        mag = _get_field(point, "mag")
        magerr_raw = _get_field(point, "magerr")
        if magerr_raw is None:
            magerr_raw = _get_field(point, "e_mag")
        try:
            magerr_f = float(magerr_raw) if magerr_raw is not None else None
        except (TypeError, ValueError):
            magerr_f = None

        lim_mag = _get_field(point, "limiting_mag")
        snr_raw = _get_field(point, "snr")
        try:
            snr_f = float(snr_raw) if snr_raw is not None else None
        except (TypeError, ValueError):
            snr_f = None

        if mag is not None:
            try:
                mag_f = float(mag)
                # Reject low-SNR forced photometry noise (SNR < 3 corresponds to magerr > ~0.362)
                low_snr = False
                if snr_f is not None:
                    low_snr = snr_f < 3.0
                elif magerr_f is not None and magerr_f > 0:
                    low_snr = magerr_f > 0.362
                if not low_snr:
                    detections.append((mjd_f, mag_f, magerr_f, filt, inst))
                    continue
                # Demote low-SNR forced photometry point to an upper limit when available
                if lim_mag is not None:
                    try:
                        upper_limits.append((mjd_f, float(lim_mag), filt, inst))
                    except (TypeError, ValueError):
                        pass
                else:
                    fluxerr = _get_field(point, "fluxerr")
                    zp_raw = _get_field(point, "zp")
                    try:
                        ferr = float(fluxerr) if fluxerr is not None else None
                        zp_f = float(zp_raw) if zp_raw is not None else 23.9
                        if ferr is not None and ferr > 0:
                            upper_limits.append(
                                (mjd_f, zp_f - 2.5 * math.log10(5.0 * ferr), filt, inst)
                            )
                    except (TypeError, ValueError):
                        pass
                continue
            except (TypeError, ValueError):
                pass

        if lim_mag is not None:
            try:
                upper_limits.append((mjd_f, float(lim_mag), filt, inst))
                continue
            except (TypeError, ValueError):
                pass

        # Fallback: convert raw flux + zero point (zp) to AB magnitude
        flux = _get_field(point, "flux")
        fluxerr = _get_field(point, "fluxerr")
        zp_raw = _get_field(point, "zp")
        try:
            zp_f = float(zp_raw) if zp_raw is not None else 23.9
            flux_f = float(flux) if flux is not None else None
            fluxerr_f = float(fluxerr) if fluxerr is not None else None
        except (TypeError, ValueError):
            continue

        if flux_f is not None and flux_f > 0:
            snr_ok = fluxerr_f is None or fluxerr_f <= 0 or (flux_f / fluxerr_f) >= 3.0
            if snr_ok:
                calc_err = (
                    round(1.0857 * fluxerr_f / flux_f, 3)
                    if (fluxerr_f is not None and fluxerr_f > 0)
                    else None
                )
                detections.append((mjd_f, zp_f - 2.5 * math.log10(flux_f), calc_err, filt, inst))
                continue

        if fluxerr_f is not None and fluxerr_f > 0:
            upper_limits.append((mjd_f, zp_f - 2.5 * math.log10(5.0 * fluxerr_f), filt, inst))

    if not detections and not photstats:
        if upper_limits:
            return f"0 detections ({len(upper_limits)} upper limits only)."
        return "No valid photometry measurements available."

    lines: list[str] = []
    detections.sort(key=lambda x: x[0])
    upper_limits.sort(key=lambda x: x[0])

    if detections:
        first_mjd, first_mag, _, first_filt, _ = detections[0]
        last_mjd, last_mag, _, last_filt, _ = detections[-1]
        peak_mjd, peak_mag, _, peak_filt, _ = min(detections, key=lambda x: x[1])
        faintest_mag = max(d[1] for d in detections)
        amplitude = faintest_mag - peak_mag
        duration_days = max(0.0, last_mjd - first_mjd)
        time_to_peak = max(0.0, peak_mjd - first_mjd)
        filters = sorted({d[3] for d in detections})
        instruments = sorted({d[4] for d in detections if d[4]})

        overview = [
            f"{len(detections)} detections ({len(upper_limits)} upper limits)",
            f"instruments={','.join(instruments) if instruments else 'unknown'}",
            f"filters={','.join(filters)}",
            f"peak_mag={peak_mag:.2f} ({peak_filt})",
            f"first_mag={first_mag:.2f} ({first_filt})",
            f"latest_mag={last_mag:.2f} ({last_filt})",
            f"amplitude={amplitude:.2f} mag",
            f"span={duration_days:.2f} d",
            f"time_to_peak={time_to_peak:.2f} d",
        ]
        if dm is not None:
            try:
                abs_peak = peak_mag - float(dm)
                overview.append(f"est_peak_abs_mag={abs_peak:.2f}")
            except (TypeError, ValueError):
                pass
        lines.append("Overview: " + "; ".join(overview))

        # Pre-detection upper limits (critical for explosion-time constraint)
        pre_limits = [u for u in upper_limits if u[0] < first_mjd]
        if pre_limits:
            last_pre = pre_limits[-1]
            dt_pre = first_mjd - last_pre[0]
            recent_pre = [u for u in pre_limits if (first_mjd - u[0]) <= 14.0]
            deepest_recent = max(recent_pre, key=lambda u: u[1]) if recent_pre else max(pre_limits, key=lambda u: u[1])
            lines.append(
                f"Pre-detection limits: last non-detection {dt_pre:.2f} d before first det "
                f"(>{last_pre[1]:.2f} in {last_pre[2]}); deepest recent limit "
                f">{deepest_recent[1]:.2f} ({deepest_recent[2]}, "
                f"{first_mjd - deepest_recent[0]:.2f} d prior)"
            )
        else:
            lines.append("Pre-detection limits: none recorded before first detection.")

        # Per-band evolution & fade/rise slopes (mag/day; positive = fading, negative = brightening)
        by_band: dict[str, list[tuple[float, float, float | None, str, str]]] = {}
        for det in detections:
            by_band.setdefault(det[3], []).append(det)

        band_summaries: list[str] = []
        for bname in sorted(by_band):
            pts = by_band[bname]
            b_peak = min(pts, key=lambda x: x[1])
            b_first, b_last = pts[0], pts[-1]
            b_span = b_last[0] - b_first[0]
            rate_parts: list[str] = []
            if b_span >= 0.2:
                overall_rate = (b_last[1] - b_first[1]) / b_span
                rate_parts.append(f"net_rate={overall_rate:+.2f} mag/d")
            post_peak_dt = b_last[0] - b_peak[0]
            if post_peak_dt >= 0.2:
                fade_rate = (b_last[1] - b_peak[1]) / post_peak_dt
                rate_parts.append(f"post_peak_fade={fade_rate:+.2f} mag/d")
            rate_str = (", " + ", ".join(rate_parts)) if rate_parts else ""
            band_summaries.append(
                f"{bname} (n={len(pts)}, span={b_span:.1f}d, first={b_first[1]:.2f}, "
                f"peak={b_peak[1]:.2f}, last={b_last[1]:.2f}{rate_str})"
            )
        lines.append(
            "Per-band photometry (dmag/dt: + fading, - brightening): "
            + " | ".join(band_summaries)
        )

        # Multi-band near-simultaneous color evolution (within 1.0 day)
        color_pairs = (("g", "r"), ("g", "i"), ("r", "i"), ("r", "z"))
        by_short: dict[str, list[tuple[float, float]]] = {}
        for det in detections:
            by_short.setdefault(_short_band_name(det[3]), []).append((det[0], det[1]))

        color_notes: list[str] = []
        for b1, b2 in color_pairs:
            pts1, pts2 = by_short.get(b1), by_short.get(b2)
            if not pts1 or not pts2:
                continue
            matched: list[tuple[float, float]] = []
            for mjd1, mag1 in pts1:
                nearest = min(pts2, key=lambda x: abs(x[0] - mjd1))
                if abs(nearest[0] - mjd1) <= 1.0:
                    matched.append((mjd1, mag1 - nearest[1]))
            if matched:
                matched.sort(key=lambda x: x[0])
                c_first_mjd, c_first = matched[0]
                c_last_mjd, c_last = matched[-1]
                if len(matched) >= 2 and (c_last_mjd - c_first_mjd) >= 0.3:
                    dc_dt = (c_last - c_first) / (c_last_mjd - c_first_mjd)
                    color_notes.append(
                        f"{b1}-{b2}: {c_first:+.2f} -> {c_last:+.2f} mag "
                        f"over {c_last_mjd - c_first_mjd:.1f}d ({dc_dt:+.2f} mag/d)"
                    )
                else:
                    color_notes.append(f"{b1}-{b2}: {c_first:+.2f} mag (n={len(matched)})")
        if color_notes:
            lines.append("Color evolution: " + "; ".join(color_notes))

        # Compact chronological timeline (up to 10 key detections + last pre-detection limit)
        key_indices = {0, len(detections) - 1}
        peak_idx = min(range(len(detections)), key=lambda i: detections[i][1])
        key_indices.add(peak_idx)
        if len(detections) <= 10:
            chosen_indices = list(range(len(detections)))
        else:
            step = (len(detections) - 1) / 7.0
            for k in range(8):
                key_indices.add(round(k * step))
            chosen_indices = sorted(key_indices)[:10]

        timeline_items: list[str] = []
        if pre_limits:
            u_mjd, u_lim, u_filt, _ = pre_limits[-1]
            timeline_items.append(f"t={u_mjd - first_mjd:+.1f}d {u_filt}>{u_lim:.2f}")
        for idx in chosen_indices:
            d_mjd, d_mag, d_err, d_filt, _ = detections[idx]
            err_s = f"±{d_err:.2f}" if d_err is not None else ""
            timeline_items.append(f"t={d_mjd - first_mjd:+.1f}d {d_filt}={d_mag:.2f}{err_s}")
        lines.append("Key epochs (dt from 1st det): " + ", ".join(timeline_items))

    # PhotStat summary (SkyPortal / Fritz pre-computed statistics).
    # Note: SkyPortal PhotStat defines rise_rate and decay_rate as -d(mag)/dt
    # (positive = brightening, negative = fading). We negate both here to match
    # our per-band d(mag)/dt convention (+ = fading, - = brightening).
    if photstats:
        ps = photstats[0] if isinstance(photstats[0], dict) else {}
        ps_parts: list[str] = []
        for key, label, fmt, sign in (
            ("num_det_global", "num_det", "{:.0f}", 1.0),
            ("num_det_no_forced_phot_global", "num_det_no_fp", "{:.0f}", 1.0),
            ("rise_rate", "rise_dmag_dt", "{:+.3f} mag/d", -1.0),
            ("decay_rate", "decay_dmag_dt", "{:+.3f} mag/d", -1.0),
            ("mean_color", "mean_color", "{:+.2f}", 1.0),
            ("time_to_non_detection", "time_to_non_det_d", "{:.2f}", 1.0),
            ("deepest_limit_global", "deepest_lim", "{:.2f}", 1.0),
            ("mag_rms_global", "mag_rms", "{:.2f}", 1.0),
        ):
            val = ps.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = sign * float(val)
                if fval == 0.0:
                    fval = 0.0
                ps_parts.append(f"{label}={fmt.format(fval)}")
        if ps_parts:
            lines.append(
                "PhotStats: "
                + ", ".join(ps_parts)
                + " (dmag/dt: + fading, - brightening)"
            )

    return "\n".join(lines)


PRIORITY_ANNOTATION_PREFIXES = (
    "sb_",
    "fleet_",
    "oracle_",
    "flare_",
    "cross-match",
    "sgscore",
)
PRIORITY_ANNOTATION_KEYS = {
    "drb",
    "rb",
    "real_bogus",
    "sn-ia",
    "sn-ii",
    "sn-ib/c",
    "slsn",
    "tde",
    "cv",
    "agn",
    "varstar",
    "transient",
    "persistent",
    "kn",
    "kilonova",
}


def summarize_annotations(annotations: list[Any] | None, max_items: int = 12) -> str:
    """Format broker, classifier, and cross-match annotations prioritizing astrophysical clues."""
    if not annotations:
        return "No broker/filter auto-annotations."

    lines: list[str] = []
    for ann in annotations[:max_items]:
        origin = str(_get_field(ann, "origin") or "unknown")
        data = _get_field(ann, "data")
        if not isinstance(data, dict) or not data:
            lines.append(f"- {origin}")
            continue

        # Normalize Solar System cross-matches (JPL-sbident) so distant unrelated bodies
        # (>= 15 arcsec) cannot trigger false asteroid classifications.
        if "sb_offset_arcsec" in data or "sb_n_matches" in data:
            sb_n = data.get("sb_n_matches")
            sb_off = data.get("sb_offset_arcsec")
            if sb_n == 0:
                lines.append(f"- {origin}: no Solar System match (sb_n_matches=0)")
                continue
            if isinstance(sb_off, (int, float)) and not isinstance(sb_off, bool):
                off_f = float(sb_off)
                if off_f >= 15.0:
                    lines.append(
                        f"- {origin}: no close Solar System match "
                        f"(nearest cataloged body is {off_f:.1f} arcsec away, unrelated)"
                    )
                    continue
                if 0.0 <= off_f < 5.0:
                    sb_name = data.get("sb_name", "unknown")
                    sb_mag = data.get("sb_magnitude")
                    mag_s = f", mag={sb_mag}" if sb_mag is not None else ""
                    lines.append(
                        f"- {origin}: CLOSE SOLAR SYSTEM MATCH "
                        f"(offset={off_f:.2f} arcsec, name={sb_name}{mag_s})"
                    )
                    continue

        # Filter out noisy numeric-only keys (e.g., raw circular/alert IDs)
        filtered_items = [
            (str(k), v)
            for k, v in data.items()
            if not str(k).isdigit() and v is not None
        ]
        if not filtered_items:
            lines.append(f"- {origin} ({len(data)} numeric entries)")
            continue

        # Separate probability-like class scores from general metadata
        prob_items: list[tuple[str, float]] = []
        meta_items: list[tuple[str, Any]] = []
        for k, v in filtered_items:
            kl = k.lower()
            is_prob_key = (
                kl.startswith(("fleet_p_", "oracle_p_", "flare_p_"))
                or kl in {"sn-ia", "sn-ii", "sn-ib/c", "slsn", "tde", "cv", "agn", "varstar", "transient", "persistent"}
            )
            if is_prob_key and isinstance(v, (int, float)) and not isinstance(v, bool):
                prob_items.append((k, float(v)))
            else:
                meta_items.append((k, v))

        # Rank metadata keys by astrophysical priority
        def _meta_priority(item: tuple[str, Any]) -> tuple[int, str]:
            kl = item[0].lower()
            if kl in PRIORITY_ANNOTATION_KEYS or kl.startswith(PRIORITY_ANNOTATION_PREFIXES):
                return (0, kl)
            if "tonight_good_count" in kl or "cross" in kl or "class" in kl:
                return (1, kl)
            return (2, kl)

        meta_items.sort(key=_meta_priority)
        prob_items.sort(key=lambda x: x[1], reverse=True)

        compact_pairs: list[str] = []
        for k, v in meta_items[:6]:
            if isinstance(v, float):
                compact_pairs.append(f"{k}={v:.3g}")
            elif isinstance(v, (str, int, bool)):
                compact_pairs.append(f"{k}={v}")
            elif isinstance(v, (list, dict)):
                compact_pairs.append(f"{k}={json.dumps(v)[:60]}")

        for k, v in prob_items[:4]:
            compact_pairs.append(f"{k}={v:.3f}")

        summary_kv = (
            ", ".join(compact_pairs) if compact_pairs else json.dumps(data)[:140]
        )
        lines.append(f"- {origin}: {summary_kv}")

    return "\n".join(lines)


def summarize_astrophysical_context(
    *,
    ra: float | None = None,
    dec: float | None = None,
    gal_lon: float | None = None,
    gal_lat: float | None = None,
    ebv: float | None = None,
    drb: float | None = None,
    redshift: float | None = None,
    redshift_error: float | None = None,
    redshift_origin: str | None = None,
    dm: float | None = None,
    luminosity_distance: float | None = None,
    tns_name: str | None = None,
    mpc_name: str | None = None,
    host: dict[str, Any] | None = None,
    passed_filters: list[Any] | None = None,
    classifications: list[Any] | None = None,
    spectra: list[Any] | None = None,
) -> str:
    """Format non-photometric astrophysical metadata for kilonova triage."""
    lines: list[str] = []

    # 1. Sky position & Galactic latitude
    pos_parts: list[str] = []
    if ra is not None and dec is not None:
        pos_parts.append(f"RA={float(ra):.5f}, Dec={float(dec):.5f}")
    if gal_lat is not None:
        b_val = float(gal_lat)
        plane_flag = " [LOW GALACTIC LATITUDE: high Galactic star/CV contamination risk]" if abs(b_val) < 15.0 else ""
        lon_part = f", l={float(gal_lon):.2f} deg" if gal_lon is not None else ""
        pos_parts.append(f"Galactic b={b_val:+.2f} deg{lon_part}{plane_flag}")
    if ebv is not None:
        pos_parts.append(f"E(B-V)={float(ebv):.3f}")
    if pos_parts:
        lines.append("Sky & Galactic context: " + "; ".join(pos_parts))

    # 2. Filters passed (active KN filters vs other filters)
    filter_names: list[str] = []
    for f in passed_filters or []:
        fname = _get_field(f, "name") if not isinstance(f, str) else f
        if fname:
            filter_names.append(str(fname))
    filter_names = list(dict.fromkeys(filter_names))
    if filter_names:
        active_kn = [f for f in filter_names if f.lower() in ACTIVE_KN_FILTERS_LOWER]
        other_filters = [f for f in filter_names if f.lower() not in ACTIVE_KN_FILTERS_LOWER]
        kn_str = ", ".join(active_kn) if active_kn else "none"
        other_str = ", ".join(other_filters) if other_filters else "none"
        lines.append(
            f"Passed filters: active_KN=[{kn_str}] | other_filters=[{other_str}]"
        )
    else:
        lines.append("Passed filters: none recorded.")

    # 3. Host galaxy, redshift, and distance
    host_parts: list[str] = []
    if redshift is not None:
        z_str = f"z={float(redshift):.5f}"
        if redshift_error is not None:
            z_str += f"±{float(redshift_error):.5f}"
        if redshift_origin:
            z_str += f" ({redshift_origin})"
        host_parts.append(z_str)
    if luminosity_distance is not None:
        host_parts.append(f"d_L={float(luminosity_distance):.1f} Mpc")
    if dm is not None:
        host_parts.append(f"DM={float(dm):.2f}")
    if isinstance(host, dict) and any(v is not None for v in host.values()):
        h_bits = []
        if host.get("name"):
            h_bits.append(f"name={host['name']}")
        if host.get("redshift") is not None:
            h_bits.append(f"host_z={float(host['redshift']):.5f}")
        if host.get("distmpc") is not None:
            h_bits.append(f"host_d={float(host['distmpc']):.1f} Mpc")
        if host.get("offset_arcsec") is not None:
            h_bits.append(f"offset={float(host['offset_arcsec']):.2f} arcsec")
        if host.get("distance_kpc") is not None:
            h_bits.append(f"sep={float(host['distance_kpc']):.2f} kpc")
        if h_bits:
            host_parts.append("host(" + ", ".join(h_bits) + ")")
    lines.append(
        "Host & Redshift: " + ("; ".join(host_parts) if host_parts else "none recorded")
    )

    # 4. Existing classifications & spectra
    if classifications:
        cl_items: list[str] = []
        for cl in classifications[:8]:
            cname = _get_field(cl, "classification")
            prob = _get_field(cl, "probability")
            is_ml = _get_field(cl, "ml")
            if cname:
                tag = "ML" if is_ml else "human"
                p_str = f" p={float(prob):.2f}" if isinstance(prob, (int, float)) else ""
                cl_items.append(f"{cname} ({tag}{p_str})")
        lines.append("Existing classifications: " + (", ".join(cl_items) if cl_items else "none"))
    else:
        lines.append("Existing classifications: none.")

    if spectra:
        sp_items = []
        for sp in spectra[:5]:
            inst = _get_field(sp, "instrument_name") or _get_field(sp, "origin") or "unknown"
            obs = str(_get_field(sp, "observed_at") or "")[:10]
            sp_items.append(f"{inst} ({obs})" if obs else str(inst))
        lines.append(f"Spectra ({len(spectra)}): " + ", ".join(sp_items))
    else:
        lines.append("Spectra: none.")

    # 5. External cross-IDs & DRB
    ext_parts = [f"drb={float(drb):.4f}" if drb is not None else "drb=unavailable"]
    if tns_name:
        ext_parts.append(f"TNS={tns_name}")
    if mpc_name:
        ext_parts.append(f"MPC_ASTEROID={mpc_name} [KNOWN SOLAR SYSTEM OBJECT]")
    lines.append("External IDs & Broker: " + "; ".join(ext_parts))

    return "\n".join(lines)


ALLOWED_TAGS = ("Icare", "keepaneye", "notIcare")
TAG_CANONICAL_MAP = {
    "icare": "Icare",
    "keepaneye": "keepaneye",
    "keep_an_eye": "keepaneye",
    "keep an eye": "keepaneye",
    "noticare": "notIcare",
    "not_icare": "notIcare",
    "not icare": "notIcare",
}
ALLOWED_PHENOMENA = (
    "Kilonova candidate",
    "Fast transient (uncertain)",
    "Supernova",
    "CV / Galactic Star",
    "AGN / Nuclear",
    "Asteroid / Solar System",
    "Bogus / Artifact",
)
PHENOMENON_CANONICAL_MAP = {p.lower(): p for p in ALLOWED_PHENOMENA}
ALLOWED_CONFIDENCE = ("high", "medium", "low")
TAG_TO_ACTION = {
    "Icare": "save",
    "keepaneye": "review",
    "notIcare": "reject",
}
TAG_CONFIDENCE_KN_SCORE = {
    ("Icare", "high"): 0.95,
    ("Icare", "medium"): 0.85,
    ("Icare", "low"): 0.75,
    ("keepaneye", "high"): 0.60,
    ("keepaneye", "medium"): 0.50,
    ("keepaneye", "low"): 0.45,
    ("notIcare", "low"): 0.25,
    ("notIcare", "medium"): 0.15,
    ("notIcare", "high"): 0.05,
}


def build_scanning_messages(
    *,
    obj_id: str,
    encoded_images: dict[str, str],
    photometry_summary: str,
    annotations_summary: str,
    drb: float | None,
    ra: float | None = None,
    dec: float | None = None,
    context_summary: str = "",
    use_triptych: bool = False,
) -> list[dict[str, Any]]:
    """Build an OpenAI-compatible multimodal chat payload for GRAMMA kilonova triage."""
    system_prompt = (
        "You are an expert time-domain astrophysicist performing kilonova (KN) candidate triage "
        "for the GRAMMA scanning group on SkyPortal/Fritz.\n"
        "DECISION HIERARCHY (CRITICAL):\n"
        "1. PRIMARY EVIDENCE: Photometry (light-curve span, rise/fade rates in mag/day, multi-band color "
        "evolution, pre-detection non-detection upper limits, peak absolute magnitude) AND astrophysical "
        "context (active KN filters vs other filters, Galactic latitude |b|, host galaxy & redshift, "
        "existing human/ML classifications, broker/classifier annotations like ORACLE/FLARE/FLEET, "
        "AGN/NED cross-matches, and JPL-sbident/MPC Solar System matches).\n"
        "2. SECONDARY EVIDENCE: Cutout images [NEW | REF | SUB]. Use cutouts ONLY to verify whether "
        "the central detection is a real point source vs an obvious subtraction/instrumental artifact "
        "and to note host galaxy / persistent stellar counterpart context. NEVER tag a clear Supernova, "
        "CV/Galactic star, AGN, or Asteroid as 'Icare' simply because its cutouts look clean.\n\n"
        "TAGGING RULES (choose exactly one 'recommended_tag'):\n"
        "- \"Icare\" (High-priority KN candidate): Real extragalactic fast transient with strong positive "
        "KN signatures — rapid evolution (fast fade >= ~0.3 mag/d, especially in bluer bands g/r, and/or "
        "rapid reddening), tight pre-detection upper limits, extragalactic context (|b| > 15 deg or "
        "plausible host with KN-like peak M ~ -14 to -17.5), active KN filter(s), and NO disqualifying "
        "SN/CV/AGN/asteroid evidence.\n"
        "- \"keepaneye\" (Ambiguous / Too young): Real transient with sparse or very young photometry "
        "(e.g., 1-3 detections or < ~3 days span, fade/color not yet constrained) and no strong "
        "disqualifying contaminant evidence, worth monitoring on the next night.\n"
        "- \"notIcare\" (Clear non-kilonova): Any candidate clearly explained by a contaminant or artifact:\n"
        "    * Supernova: slow evolution (fade < ~0.15 mag/d, long span > ~15 d), bright M_peak <= -18.5, "
        "or confident human/ML SN classification (ORACLE/FLARE/FLEET/oracle_omni).\n"
        "    * CV / Galactic Star: low Galactic latitude (|b| < 15 deg) with stellar/blue/flat/erratic "
        "behavior, persistent star in REF, or CV/Varstar classifier.\n"
        "    * AGN / Nuclear: nuclear persistent/erratic source, Cross-match_AGN, or strong AGN score.\n"
        "    * Asteroid / Solar System: MPC_ASTEROID or close JPL-sbident match (sb_offset_arcsec < 5\"), "
        "or single-night moving object.\n"
        "    * Bogus / Artifact: prominent dipole, hot pixel, cosmic ray, or empty noise in SUB.\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema and key order "
        "(analyze evidence BEFORE deciding the final phenomenon and tag; no markdown outside JSON):\n"
        "{\n"
        '  "key_evidence": array of 2-4 concise bullet strings (start with photometry/rates/color, then context/classifiers, then cutouts),\n'
        '  "clean_point_source": boolean,\n'
        '  "defects": array of strings from ["hot_pixel", "saturation", "cosmic_ray", "bad_subtraction", "misalignment"],\n'
        '  "justification": string (2-3 concise astrophysical sentences synthesizing the evidence into the final classification),\n'
        '  "likely_phenomenon": "Kilonova candidate" | "Fast transient (uncertain)" | "Supernova" | '
        '"CV / Galactic Star" | "AGN / Nuclear" | "Asteroid / Solar System" | "Bogus / Artifact",\n'
        '  "recommended_tag": "Icare" | "keepaneye" | "notIcare",\n'
        '  "confidence": "high" | "medium" | "low",\n'
        '  "scanner_comment": string (one compact line starting with "[<recommended_tag> | <likely_phenomenon>]" matching the exact fields above, e.g. "[notIcare | Supernova] 75d slow fade (+0.04 mag/d), M_peak=-19.1, SN Ia.")\n'
        "}\n"
        "Do not output any numerical score outside the JSON object."
    )

    available_order = [t for t in REQUIRED_THUMBNAIL_TYPES if t in encoded_images]
    missing_order = [t for t in REQUIRED_THUMBNAIL_TYPES if t not in encoded_images]

    if use_triptych:
        missing_note = (
            f" Missing panels marked MISSING: {', '.join(missing_order)}."
            if missing_order
            else ""
        )
        cutout_instruction = (
            "Attached cutout image (SECONDARY CHECK ONLY): single horizontal triptych "
            f"[NEW | REF | SUB] from left to right.{missing_note}"
        )
    else:
        cutout_instruction = (
            f"Attached cutouts (SECONDARY CHECK ONLY) in order: {', '.join(available_order)}."
        )

    if context_summary:
        ctx_block = context_summary
    else:
        coords_str = (
            f"RA={ra:.5f}, Dec={dec:.5f}"
            if (ra is not None and dec is not None)
            else "unknown"
        )
        drb_str = f"{drb:.4f}" if drb is not None else "unavailable"
        ctx_block = f"Coordinates: {coords_str}\nBroker real-bogus score (drb): {drb_str}"

    user_text = (
        f"Candidate ID: {obj_id}\n\n"
        f"=== PHOTOMETRY & LIGHT CURVE (PRIMARY EVIDENCE) ===\n{photometry_summary}\n\n"
        f"=== ASTROPHYSICAL CONTEXT & FILTERS (PRIMARY EVIDENCE) ===\n{ctx_block}\n\n"
        f"=== BROKER / CLASSIFIER ANNOTATIONS (PRIMARY EVIDENCE) ===\n{annotations_summary}\n\n"
        f"=== CUTOUTS (SECONDARY CHECK) ===\n{cutout_instruction}"
    )

    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
    if use_triptych:
        user_content.append(
            {
                "type": "image_url",
                "image_url": {"url": build_triptych_data_uri(encoded_images)},
            }
        )
    else:
        for t_type in available_order:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": encoded_images[t_type]},
                }
            )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def call_multimodal_model(
    messages: list[dict[str, Any]],
    *,
    llm_config: LLMProviderConfig,
    is_private: bool = False,
) -> str:
    """Send multimodal messages to either the local VLM (for private data) or configured endpoint."""
    if is_private:
        if llm_config.local_base_url and llm_config.local_model:
            target_url = llm_config.local_base_url
            target_key = llm_config.local_api_key
            target_model = llm_config.local_model
        elif is_trusted_private_url(
            llm_config.base_url, llm_config.trusted_private_hosts
        ):
            target_url = llm_config.base_url
            target_key = llm_config.api_key
            target_model = llm_config.model
        else:
            raise PrivacyViolationError(
                "Candidate contains private stream metadata (e.g., GRAMMA/Caltech), "
                "but neither a local VLM endpoint nor a trusted academic HTTPS endpoint "
                "(e.g., ellm.nrp-nautilus.io) is configured. Refusing to send private data "
                "to an untrusted external server."
            )
    else:
        target_url = llm_config.base_url
        target_key = llm_config.api_key
        target_model = llm_config.model

    if is_private and not is_trusted_private_url(
        target_url, llm_config.trusted_private_hosts
    ):
        raise PrivacyViolationError(
            f"Refusing to send private candidate data to untrusted URL: {target_url}"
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
        "response_format": {"type": "json_object"},
    }
    if not llm_config.thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    response = requests.post(
        endpoint, headers=headers, json=payload, timeout=llm_config.timeout
    )
    if getattr(response, "status_code", None) in (400, 422) and "response_format" in payload:
        fallback_payload = {k: v for k, v in payload.items() if k != "response_format"}
        response = requests.post(
            endpoint, headers=headers, json=fallback_payload, timeout=llm_config.timeout
        )
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise ValueError(f"Empty choices returned by VLM endpoint {endpoint}")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    finish_reason = choices[0].get("finish_reason")
    reasoning_len = len(message.get("reasoning_content") or message.get("reasoning") or "")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(
            f"Empty message content returned by VLM endpoint {endpoint} "
            f"(finish_reason={finish_reason}, reasoning_len={reasoning_len}, "
            f"max_tokens={llm_config.max_tokens})"
        )
    if finish_reason == "length" and not content.strip().rstrip("`").strip().endswith("}"):
        raise ValueError(
            f"Truncated response from VLM endpoint {endpoint} "
            f"(finish_reason=length, content_len={len(content)}, "
            f"reasoning_len={reasoning_len}, max_tokens={llm_config.max_tokens})"
        )
    return content


def parse_model_response(raw_text: str) -> dict[str, Any]:
    """Parse and validate the model's JSON kilonova triage and cutout observations."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Model returned an empty response.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    elif not cleaned.startswith("{"):
        brace_match = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Model response is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("Model JSON payload must be an object.")

    if "clean_point_source" not in parsed or not isinstance(
        parsed["clean_point_source"], bool
    ):
        raise ValueError("Model JSON must contain boolean field 'clean_point_source'.")

    raw_defects = parsed.get("defects") or []
    if not isinstance(raw_defects, list):
        raise ValueError("Model JSON field 'defects' must be a list.")

    filtered_defects: list[str] = []
    for item in raw_defects:
        if (
            isinstance(item, str)
            and item in ALLOWED_DEFECTS
            and item not in filtered_defects
        ):
            filtered_defects.append(item)

    raw_tag = parsed.get("recommended_tag")
    recommended_tag: str | None = None
    if isinstance(raw_tag, str) and raw_tag.strip():
        recommended_tag = TAG_CANONICAL_MAP.get(raw_tag.strip().lower())

    raw_phenom = parsed.get("likely_phenomenon")
    likely_phenomenon: str | None = None
    if isinstance(raw_phenom, str) and raw_phenom.strip():
        low_p = raw_phenom.strip().lower()
        likely_phenomenon = PHENOMENON_CANONICAL_MAP.get(low_p)
        if likely_phenomenon is None:
            # Fuzzy fallback for minor model wording variations (word-bounded acronyms)
            if "kilonova" in low_p or re.search(r"\bkn\b", low_p):
                likely_phenomenon = "Kilonova candidate"
            elif "fast" in low_p or "uncertain" in low_p:
                likely_phenomenon = "Fast transient (uncertain)"
            elif re.search(r"\bagn\b|\bqso\b", low_p) or "nuclear" in low_p:
                likely_phenomenon = "AGN / Nuclear"
            elif re.search(r"\bcv\b", low_p) or "star" in low_p or "galactic" in low_p:
                likely_phenomenon = "CV / Galactic Star"
            elif "asteroid" in low_p or "solar" in low_p or "minor planet" in low_p:
                likely_phenomenon = "Asteroid / Solar System"
            elif "bogus" in low_p or "artifact" in low_p:
                likely_phenomenon = "Bogus / Artifact"
            elif "supernova" in low_p or re.search(r"\bsn\b", low_p):
                likely_phenomenon = "Supernova"

    raw_conf = parsed.get("confidence")
    confidence = "medium"
    if isinstance(raw_conf, str) and raw_conf.strip().lower() in ALLOWED_CONFIDENCE:
        confidence = raw_conf.strip().lower()

    raw_evidence = parsed.get("key_evidence")
    key_evidence: list[str] = []
    if isinstance(raw_evidence, list):
        for entry in raw_evidence[:5]:
            s = str(entry).strip()
            if s:
                key_evidence.append(s)

    justification = str(parsed.get("justification") or "").strip()
    if not justification:
        justification = (
            "Clean point source detected in difference image."
            if parsed["clean_point_source"]
            else "Potential instrumental or subtraction artifact detected."
        )

    scanner_comment = str(parsed.get("scanner_comment") or "").strip()
    if not scanner_comment and recommended_tag:
        phen_label = likely_phenomenon or "Unclassified"
        scanner_comment = f"[{recommended_tag} | {phen_label}] {justification}"

    return {
        "clean_point_source": parsed["clean_point_source"],
        "defects": filtered_defects,
        "justification": justification,
        "recommended_tag": recommended_tag,
        "has_explicit_tag": recommended_tag is not None,
        "likely_phenomenon": likely_phenomenon,
        "confidence": confidence,
        "key_evidence": key_evidence,
        "scanner_comment": scanner_comment,
    }


DIRECT_TRANSIENT_PROB_KEYS = (
    "drb",
    "rb",
    "real_bogus",
    "Transient",
    "transient_prob",
    "flare_confidence",
)

TRANSIENT_CLASS_PROB_KEYS = (
    "SN-Ia",
    "SN-II",
    "SN-Ib/c",
    "SLSN",
    "TDE",
    "oracle_p_SN-Ia",
    "oracle_p_SN-II",
    "oracle_p_SN-Ib/c",
    "oracle_p_SLSN",
    "flare_p_SN_Ia",
    "flare_p_SN_CC",
    "flare_p_SLSN",
    "flare_p_TDE",
    "fleet_p_SNIa",
    "fleet_p_SNII",
    "fleet_p_SNIbc",
    "fleet_p_SNIIn",
    "fleet_p_SNIIb",
    "fleet_p_SLSNI",
    "fleet_p_SLSNII",
    "fleet_p_TDE",
)


def extract_annotation_score(
    annotations: list[Any] | None,
) -> tuple[float | None, list[str]]:
    """Derive a normalized [0, 1] astrophysical prior score from broker/classifier annotations."""
    if not annotations:
        return None, []

    classifier_scores: list[float] = []
    signals: list[str] = []
    solar_system_penalty = 0.0

    for ann in annotations:
        origin = str(_get_field(ann, "origin") or "unknown")
        data = _get_field(ann, "data")
        if not isinstance(data, dict) or not data:
            continue

        # Check for close Solar System minor planet crossmatch (e.g., JPL-sbident)
        sb_offset = data.get("sb_offset_arcsec")
        if isinstance(sb_offset, (int, float)) and not isinstance(sb_offset, bool):
            if 0.0 <= float(sb_offset) < 5.0:
                solar_system_penalty = max(solar_system_penalty, 0.4)
                signals.append(f"{origin}:sb_offset={float(sb_offset):.2f}arcsec")

        direct_val: float | None = None
        for key in DIRECT_TRANSIENT_PROB_KEYS:
            val = data.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if 0.0 <= fval <= 1.0:
                    direct_val = fval
                    signals.append(f"{origin}:{key}={fval:.3f}")
                    break

        if direct_val is not None:
            classifier_scores.append(direct_val)
            continue

        class_probs: list[float] = []
        for key in TRANSIENT_CLASS_PROB_KEYS:
            val = data.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                fval = float(val)
                if 0.0 <= fval <= 1.0:
                    class_probs.append(fval)

        if class_probs:
            summed = min(1.0, sum(class_probs))
            classifier_scores.append(summed)
            signals.append(f"{origin}:transient_sum={summed:.3f}")

    if not classifier_scores and solar_system_penalty <= 0.0:
        return None, []

    base_prior = (
        sum(classifier_scores) / len(classifier_scores) if classifier_scores else 0.5
    )
    final_prior = round(max(0.0, min(1.0, base_prior - solar_system_penalty)), 4)
    return final_prior, list(dict.fromkeys(signals))


def compute_scan_score(
    *,
    drb: float | None,
    clean_point_source: bool,
    defects: list[str],
    annotations: list[Any] | None = None,
    annotation_score: float | None = None,
    policy: ScoringPolicy | None = None,
) -> dict[str, Any]:
    """Deterministically compute image_quality, unified score, and suggested_action."""
    pol = policy or ScoringPolicy()
    base_img = pol.clean_base_score if clean_point_source else pol.unclean_base_score
    raw_img_quality = base_img - pol.defect_penalty * len(defects)
    image_quality = max(0.0, min(1.0, raw_img_quality))

    resolved_ann_score = annotation_score
    if resolved_ann_score is None and annotations is not None:
        resolved_ann_score, _ = extract_annotation_score(annotations)

    if drb is not None:
        clamped_drb = max(0.0, min(1.0, float(drb)))
        total_weight = pol.drb_weight + pol.image_weight
        if total_weight <= 0:
            raw_score = image_quality
        else:
            raw_score = (
                pol.drb_weight * clamped_drb + pol.image_weight * image_quality
            ) / total_weight
        drb_available = True
        score_source = "drb+image"
    elif pol.use_annotation_score_when_drb_missing and resolved_ann_score is not None:
        clamped_ann = max(0.0, min(1.0, float(resolved_ann_score)))
        total_weight = pol.annotation_weight + pol.image_weight
        if total_weight <= 0:
            raw_score = image_quality
        else:
            raw_score = (
                pol.annotation_weight * clamped_ann + pol.image_weight * image_quality
            ) / total_weight
        drb_available = False
        score_source = "annotations+image"
    else:
        drb_available = False
        score_source = "image_only"
        if pol.renormalize_when_drb_missing:
            raw_score = image_quality
        else:
            raw_score = pol.image_weight * image_quality

    score = round(max(0.0, min(1.0, raw_score)), 4)
    image_quality = round(image_quality, 4)

    if score >= pol.save_threshold:
        suggested_action = "save"
    elif score < pol.reject_threshold:
        suggested_action = "reject"
    else:
        suggested_action = "review"

    return {
        "score": score,
        "image_quality": image_quality,
        "drb_available": drb_available,
        "annotation_score": resolved_ann_score,
        "score_source": score_source,
        "suggested_action": suggested_action,
    }


def compute_galactic_coords(
    ra: float | None,
    dec: float | None,
) -> tuple[float | None, float | None]:
    """Convert J2000 equatorial (ra, dec) in degrees to Galactic (gal_lon, gal_lat)."""
    if ra is None or dec is None:
        return None, None
    try:
        ra_rad = math.radians(float(ra))
        dec_rad = math.radians(float(dec))
    except (TypeError, ValueError):
        return None, None

    ra_ngp = math.radians(192.85948)
    dec_ngp = math.radians(27.12825)
    l_ncp = 122.93192

    sin_b = (
        math.sin(dec_rad) * math.sin(dec_ngp)
        + math.cos(dec_rad) * math.cos(dec_ngp) * math.cos(ra_rad - ra_ngp)
    )
    sin_b = max(-1.0, min(1.0, sin_b))
    gal_lat = math.degrees(math.asin(sin_b))

    y = math.cos(dec_rad) * math.sin(ra_rad - ra_ngp)
    x = (
        math.sin(dec_rad) * math.cos(dec_ngp)
        - math.cos(dec_rad) * math.sin(dec_ngp) * math.cos(ra_rad - ra_ngp)
    )
    gal_lon = (l_ncp - math.degrees(math.atan2(y, x))) % 360.0
    return round(gal_lon, 4), round(gal_lat, 4)


PHOTSTAT_EXPORT_FIELDS = (
    "num_obs_global",
    "num_det_global",
    "num_det_no_forced_phot_global",
    "num_obs_per_filter",
    "num_det_per_filter",
    "first_detected_mjd",
    "first_detected_mag",
    "first_detected_filter",
    "first_detected_no_forced_phot_mjd",
    "first_detected_no_forced_phot_mag",
    "first_detected_no_forced_phot_filter",
    "last_detected_mjd",
    "last_detected_mag",
    "last_detected_filter",
    "last_detected_no_forced_phot_mjd",
    "last_detected_no_forced_phot_mag",
    "last_detected_no_forced_phot_filter",
    "peak_mjd_global",
    "peak_mag_global",
    "peak_mag_per_filter",
    "peak_mjd_per_filter",
    "faintest_mag_global",
    "mean_mag_global",
    "mag_rms_global",
    "mean_color",
    "rise_rate",
    "decay_rate",
    "last_non_detection_mjd",
    "time_to_non_detection",
    "deepest_limit_global",
    "deepest_limit_per_filter",
    "predetection_mjds",
    "recent_obs_mjd",
)


def serialize_photstats(photstats: list[Any] | None) -> list[dict[str, Any]]:
    """Extract key astrophysical metrics from SQLAlchemy PhotStat rows or dicts."""
    serialized: list[dict[str, Any]] = []
    for ps in photstats or []:
        row: dict[str, Any] = {}
        for field in PHOTSTAT_EXPORT_FIELDS:
            val = _get_field(ps, field)
            if val is not None:
                row[field] = val
        if row:
            serialized.append(row)
    return serialized


def scan_candidate(
    *,
    obj_id: str,
    thumbnails: list[Any] | dict[str, Any] | None,
    photometry: list[Any] | None = None,
    photstats: list[dict[str, Any]] | None = None,
    annotations: list[Any] | None = None,
    classifications: list[Any] | None = None,
    spectra: list[Any] | None = None,
    drb: float | None = None,
    ra: float | None = None,
    dec: float | None = None,
    gal_lon: float | None = None,
    gal_lat: float | None = None,
    ebv: float | None = None,
    redshift: float | None = None,
    redshift_error: float | None = None,
    redshift_origin: str | None = None,
    dm: float | None = None,
    luminosity_distance: float | None = None,
    tns_name: str | None = None,
    mpc_name: str | None = None,
    host: dict[str, Any] | None = None,
    obj_altdata: dict[str, Any] | None = None,
    passed_filters: list[Any] | None = None,
    saved_groups: list[Any] | None = None,
    base_dir: str | Path | None = None,
    skyportal_base_url: str | None = None,
    skyportal_token: str | None = None,
    llm_config: LLMProviderConfig | None = None,
    policy: ScoringPolicy | None = None,
    model_fn: ModelCallable | None = None,
    use_triptych: bool = False,
) -> dict[str, Any]:
    """Run the end-to-end multimodal kilonova triage pipeline on a single candidate."""
    is_private, privacy_reasons = detect_private_data(
        photometry=photometry,
        annotations=annotations,
        passed_filters=passed_filters,
        saved_groups=saved_groups,
    )

    encoded_images, missing_images = resolve_thumbnails(
        thumbnails,
        base_dir=base_dir,
        skyportal_base_url=skyportal_base_url,
        skyportal_token=skyportal_token,
    )

    photometry_summary = summarize_photometry(
        photometry, photstats=photstats, dm=dm
    )
    annotations_summary = summarize_annotations(annotations)
    context_summary = summarize_astrophysical_context(
        ra=ra,
        dec=dec,
        gal_lon=gal_lon,
        gal_lat=gal_lat,
        ebv=ebv,
        drb=drb,
        redshift=redshift,
        redshift_error=redshift_error,
        redshift_origin=redshift_origin,
        dm=dm,
        luminosity_distance=luminosity_distance,
        tns_name=tns_name,
        mpc_name=mpc_name,
        host=host,
        passed_filters=passed_filters,
        classifications=classifications,
        spectra=spectra,
    )
    messages = build_scanning_messages(
        obj_id=obj_id,
        encoded_images=encoded_images,
        photometry_summary=photometry_summary,
        annotations_summary=annotations_summary,
        context_summary=context_summary,
        drb=drb,
        ra=ra,
        dec=dec,
        use_triptych=use_triptych,
    )

    if model_fn is not None:
        raw_response = model_fn(messages)
    else:
        cfg = llm_config or load_llm_config()
        raw_response = call_multimodal_model(
            messages, llm_config=cfg, is_private=is_private
        )

    observations = parse_model_response(raw_response)
    scoring = compute_scan_score(
        drb=drb,
        clean_point_source=observations["clean_point_source"],
        defects=observations["defects"],
        annotations=annotations,
        policy=policy,
    )

    if observations["has_explicit_tag"]:
        recommended_tag = observations["recommended_tag"]
        confidence = observations["confidence"]
        suggested_action = TAG_TO_ACTION[recommended_tag]
        final_score = TAG_CONFIDENCE_KN_SCORE.get((recommended_tag, confidence), 0.5)
        score_source = "kilonova_triage"
        likely_phenomenon = observations["likely_phenomenon"] or (
            "Kilonova candidate"
            if recommended_tag == "Icare"
            else "Fast transient (uncertain)"
            if recommended_tag == "keepaneye"
            else "Bogus / Artifact"
        )
    else:
        # Backwards-compatible fallback when a legacy mock omits kilonova triage fields
        suggested_action = scoring["suggested_action"]
        final_score = scoring["score"]
        score_source = scoring["score_source"]
        confidence = "medium"
        recommended_tag = "notIcare" if suggested_action == "reject" else "keepaneye"
        likely_phenomenon = (
            "Bogus / Artifact"
            if not observations["clean_point_source"]
            else "Fast transient (uncertain)"
        )

    scanner_comment = observations["scanner_comment"] or (
        f"[{recommended_tag} | {likely_phenomenon}] {observations['justification']}"
    )

    return {
        "obj_id": obj_id,
        "recommended_tag": recommended_tag,
        "likely_phenomenon": likely_phenomenon,
        "confidence": confidence,
        "key_evidence": observations["key_evidence"],
        "scanner_comment": scanner_comment,
        "score": final_score,
        "image_score": scoring["score"],
        "drb": drb,
        "drb_available": scoring["drb_available"],
        "annotation_score": scoring["annotation_score"],
        "score_source": score_source,
        "image_quality": scoring["image_quality"],
        "clean_point_source": observations["clean_point_source"],
        "defects": observations["defects"],
        "justification": observations["justification"],
        "suggested_action": suggested_action,
        "missing_images": missing_images,
        "is_private": is_private,
        "privacy_reasons": privacy_reasons,
        "scoring_policy": asdict(policy or ScoringPolicy()),
    }


def scan(
    inputs: dict[str, Any],
    assistant_cfg: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compatibility wrapper called by CandidateScanHandler with loaded inputs."""
    if "llm_config" not in kwargs:
        wrapped_cfg = (
            {"app.assistant": assistant_cfg} if assistant_cfg is not None else None
        )
        kwargs["llm_config"] = load_llm_config(wrapped_cfg)

    kwargs.setdefault("use_triptych", True)
    try:
        return scan_candidate(
            obj_id=inputs["obj_id"],
            thumbnails=inputs.get("thumbnails"),
            photometry=inputs.get("photometry"),
            photstats=inputs.get("photstats"),
            annotations=inputs.get("annotations"),
            classifications=inputs.get("classifications"),
            spectra=inputs.get("spectra"),
            drb=inputs.get("drb"),
            ra=inputs.get("ra"),
            dec=inputs.get("dec"),
            gal_lon=inputs.get("gal_lon"),
            gal_lat=inputs.get("gal_lat"),
            ebv=inputs.get("ebv"),
            redshift=inputs.get("redshift"),
            redshift_error=inputs.get("redshift_error"),
            redshift_origin=inputs.get("redshift_origin"),
            dm=inputs.get("dm"),
            luminosity_distance=inputs.get("luminosity_distance"),
            tns_name=inputs.get("tns_name"),
            mpc_name=inputs.get("mpc_name"),
            host=inputs.get("host"),
            obj_altdata=inputs.get("obj_altdata"),
            passed_filters=inputs.get("passed_filters"),
            saved_groups=inputs.get("saved_groups"),
            **kwargs,
        )
    except ScanError:
        raise
    except (ValueError, requests.RequestException) as exc:
        raise ScanError(str(exc)) from exc


async def load_candidate_inputs(
    session: Any,
    obj_id: str,
    user_or_token: Any,
) -> dict[str, Any] | None:
    """Asynchronously load an Obj's full astrophysical context (photometry, photstats,
    classifications, spectra, host/redshift, galactic coords, annotations, filters, thumbnails).
    """
    from sqlalchemy.orm import selectinload

    from skyportal.models import (
        Annotation,
        Candidate,
        Classification,
        Filter,
        Group,
        Obj,
        Photometry,
        Source,
        Spectrum,
        Thumbnail,
    )

    obj = (
        await session.scalars(
            Obj.select(user_or_token)
            .options(selectinload(Obj.photstats), selectinload(Obj.host))
            .where(Obj.id == obj_id)
        )
    ).first()
    if obj is None:
        return None

    thumbnails = (
        await session.scalars(
            Thumbnail.select(user_or_token).where(
                Thumbnail.obj_id == obj_id,
                Thumbnail.type.in_(ALL_SCAN_THUMBNAIL_TYPES),
            )
        )
    ).all()

    photometry = (
        await session.scalars(
            Photometry.select(user_or_token)
            .options(
                selectinload(Photometry.groups),
                selectinload(Photometry.instrument),
            )
            .where(Photometry.obj_id == obj_id)
            .order_by(Photometry.mjd.asc())
        )
    ).all()

    annotations = (
        await session.scalars(
            Annotation.select(user_or_token)
            .options(selectinload(Annotation.groups))
            .where(Annotation.obj_id == obj_id)
        )
    ).all()

    classifications: list[dict[str, Any]] = []
    try:
        raw_cls = (
            await session.scalars(
                Classification.select(user_or_token).where(
                    Classification.obj_id == obj_id
                )
            )
        ).all()
        for cl in raw_cls:
            created = getattr(cl, "created_at", None)
            classifications.append(
                {
                    "classification": getattr(cl, "classification", None),
                    "probability": getattr(cl, "probability", None),
                    "ml": getattr(cl, "ml", None),
                    "author_name": getattr(cl, "author_name", None),
                    "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
                }
            )
    except Exception:
        classifications = []

    spectra: list[dict[str, Any]] = []
    try:
        raw_spectra = (
            await session.scalars(
                Spectrum.select(user_or_token)
                .options(selectinload(Spectrum.instrument))
                .where(Spectrum.obj_id == obj_id)
            )
        ).all()
        for sp in raw_spectra:
            obs_at = getattr(sp, "observed_at", None)
            inst = getattr(sp, "instrument", None)
            spectra.append(
                {
                    "observed_at": obs_at.isoformat() if hasattr(obs_at, "isoformat") else obs_at,
                    "origin": getattr(sp, "origin", None),
                    "type": getattr(sp, "type", None),
                    "label": getattr(sp, "label", None),
                    "instrument_name": getattr(inst, "name", None) if inst is not None else None,
                }
            )
    except Exception:
        spectra = []

    passed_filters: list[str] = []
    try:
        filter_names = (
            await session.scalars(
                Filter.select(user_or_token, columns=[Filter.name])
                .join(Candidate, Candidate.filter_id == Filter.id)
                .where(Candidate.obj_id == obj_id)
            )
        ).all()
        passed_filters = list(dict.fromkeys(str(name) for name in filter_names if name))
    except Exception:
        passed_filters = []

    saved_groups: list[str] = []
    try:
        group_names = (
            await session.scalars(
                Group.select(user_or_token, columns=[Group.name])
                .join(Source, Source.group_id == Group.id)
                .where(Source.obj_id == obj_id, Source.active.is_(True))
            )
        ).all()
        saved_groups = list(dict.fromkeys(str(name) for name in group_names if name))
    except Exception:
        saved_groups = []

    serialized_thumbnails = [
        {
            "type": getattr(thumb, "type", None),
            "file_uri": getattr(thumb, "file_uri", None),
            "public_url": getattr(thumb, "public_url", None),
        }
        for thumb in thumbnails
    ]

    serialized_photometry = []
    for point in photometry:
        mag_val = getattr(point, "mag", None)
        magerr_val = getattr(point, "e_mag", None)
        if magerr_val is None:
            magerr_val = getattr(point, "magerr", None)
        flux_val = getattr(point, "flux", None)
        fluxerr_val = getattr(point, "fluxerr", None)
        zp_val = getattr(point, "zp", None)
        lim_mag_val = getattr(point, "limiting_mag", None)
        if lim_mag_val is None and fluxerr_val is not None:
            try:
                ferr = float(fluxerr_val)
                if ferr > 0:
                    zp_f = float(zp_val) if zp_val is not None else 23.9
                    lim_mag_val = round(zp_f - 2.5 * math.log10(5.0 * ferr), 3)
            except (TypeError, ValueError):
                lim_mag_val = None
        serialized_photometry.append(
            {
                "mjd": getattr(point, "mjd", None),
                "filter": getattr(point, "filter", None),
                "mag": mag_val,
                "magerr": magerr_val,
                "snr": getattr(point, "snr", None),
                "limiting_mag": lim_mag_val,
                "magsys": getattr(point, "magsys", None),
                "flux": flux_val,
                "fluxerr": fluxerr_val,
                "zp": zp_val,
                "origin": getattr(point, "origin", None),
                "altdata": getattr(point, "altdata", None),
                "instrument_name": (
                    point.instrument.name
                    if getattr(point, "instrument", None) is not None
                    else getattr(point, "instrument_name", None)
                ),
                "groups": [
                    grp.name
                    for grp in (getattr(point, "groups", None) or [])
                    if getattr(grp, "name", None)
                ],
            }
        )

    serialized_annotations = [
        {
            "origin": getattr(ann, "origin", None),
            "data": getattr(ann, "data", None),
            "groups": [
                grp.name
                for grp in (getattr(ann, "groups", None) or [])
                if getattr(grp, "name", None)
            ],
        }
        for ann in annotations
    ]

    ra = getattr(obj, "ra", None)
    dec = getattr(obj, "dec", None)
    gal_lon = getattr(obj, "gal_lon", None)
    gal_lat = getattr(obj, "gal_lat", None)
    if gal_lon is None or gal_lat is None:
        calc_lon, calc_lat = compute_galactic_coords(ra, dec)
        if gal_lon is None:
            gal_lon = calc_lon
        if gal_lat is None:
            gal_lat = calc_lat

    def _safe_prop(target: Any, attr: str) -> Any:
        try:
            return getattr(target, attr, None)
        except Exception:
            return None

    host_obj = getattr(obj, "host", None)
    host_info: dict[str, Any] | None = None
    if host_obj is not None:
        host_info = {
            "name": getattr(host_obj, "name", None),
            "redshift": getattr(host_obj, "redshift", None),
            "distmpc": getattr(host_obj, "distmpc", None),
            "offset_arcsec": _safe_prop(obj, "host_offset"),
            "distance_kpc": _safe_prop(obj, "host_distance"),
        }

    return {
        "obj_id": obj.id,
        "ra": ra,
        "dec": dec,
        "gal_lon": gal_lon,
        "gal_lat": gal_lat,
        "ebv": _safe_prop(obj, "ebv"),
        "drb": getattr(obj, "score", None),
        "redshift": getattr(obj, "redshift", None),
        "redshift_error": getattr(obj, "redshift_error", None),
        "redshift_origin": getattr(obj, "redshift_origin", None),
        "dm": _safe_prop(obj, "dm"),
        "luminosity_distance": _safe_prop(obj, "luminosity_distance"),
        "tns_name": getattr(obj, "tns_name", None),
        "mpc_name": getattr(obj, "mpc_name", None),
        "host": host_info,
        "obj_altdata": getattr(obj, "altdata", None),
        "photstats": serialize_photstats(getattr(obj, "photstats", None)),
        "thumbnails": serialized_thumbnails,
        "photometry": serialized_photometry,
        "annotations": serialized_annotations,
        "classifications": classifications,
        "spectra": spectra,
        "passed_filters": passed_filters,
        "saved_groups": saved_groups,
    }
