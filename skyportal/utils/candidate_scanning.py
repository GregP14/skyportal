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
    max_tokens: int = 2048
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
        raw_max_tokens = 2048

    return LLMProviderConfig(
        base_url=str(base_url).rstrip("/"),
        api_key=str(api_key),
        model=str(model),
        local_base_url=str(local_base_url).rstrip("/") if local_base_url else None,
        local_api_key=str(local_api_key),
        local_model=str(local_model) if local_model else None,
        timeout=float(raw_timeout),
        max_tokens=int(raw_max_tokens),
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


def summarize_photometry(photometry: list[Any] | None) -> str:
    """Summarize detections, upper limits, amplitude, filters, and rise/fade timing.

    Supports both pre-computed magnitudes (`mag`, `limiting_mag`) and raw flux
    measurements (`flux`, `fluxerr`, `zp`) as stored in SkyPortal's Photometry model.
    """
    if not photometry:
        return "No photometry points available."

    detections: list[tuple[float, float, str]] = []
    upper_limits: list[tuple[float, float, str]] = []

    for point in photometry:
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
        mag = _get_field(point, "mag")
        lim_mag = _get_field(point, "limiting_mag")

        if mag is not None:
            try:
                detections.append((mjd_f, float(mag), filt))
                continue
            except (TypeError, ValueError):
                pass

        if lim_mag is not None:
            try:
                upper_limits.append((mjd_f, float(lim_mag), filt))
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
                detections.append((mjd_f, zp_f - 2.5 * math.log10(flux_f), filt))
                continue

        if fluxerr_f is not None and fluxerr_f > 0:
            upper_limits.append((mjd_f, zp_f - 2.5 * math.log10(5.0 * fluxerr_f), filt))

    if not detections:
        if upper_limits:
            return f"0 detections ({len(upper_limits)} upper limits only)."
        return "No valid photometry measurements available."

    detections.sort(key=lambda x: x[0])
    first_mjd, first_mag, _ = detections[0]
    last_mjd, last_mag, _ = detections[-1]
    peak_mjd, peak_mag, peak_filt = min(detections, key=lambda x: x[1])
    faintest_mag = max(d[1] for d in detections)
    amplitude = faintest_mag - peak_mag
    duration_days = max(0.0, last_mjd - first_mjd)
    time_to_peak = max(0.0, peak_mjd - first_mjd)
    filters = sorted({d[2] for d in detections})

    parts = [
        f"{len(detections)} detections ({len(upper_limits)} upper limits)",
        f"filters={','.join(filters)}",
        f"peak_mag={peak_mag:.2f} ({peak_filt})",
        f"first_mag={first_mag:.2f}",
        f"latest_mag={last_mag:.2f}",
        f"amplitude={amplitude:.2f} mag",
        f"span={duration_days:.2f} d",
        f"time_to_peak={time_to_peak:.2f} d",
    ]
    return "; ".join(parts)


def summarize_annotations(annotations: list[Any] | None, max_items: int = 8) -> str:
    """Format broker and filter auto-annotations into a compact context string."""
    if not annotations:
        return "No broker/filter auto-annotations."

    lines: list[str] = []
    for ann in annotations[:max_items]:
        origin = str(_get_field(ann, "origin") or "unknown")
        data = _get_field(ann, "data")
        if isinstance(data, dict) and data:
            compact_pairs: list[str] = []
            for k, v in list(data.items())[:6]:
                if isinstance(v, float):
                    compact_pairs.append(f"{k}={v:.3g}")
                elif isinstance(v, (str, int, bool)):
                    compact_pairs.append(f"{k}={v}")
            summary_kv = (
                ", ".join(compact_pairs) if compact_pairs else json.dumps(data)[:120]
            )
            lines.append(f"- {origin}: {summary_kv}")
        else:
            lines.append(f"- {origin}")

    return "\n".join(lines)


def build_scanning_messages(
    *,
    obj_id: str,
    encoded_images: dict[str, str],
    photometry_summary: str,
    annotations_summary: str,
    drb: float | None,
    ra: float | None = None,
    dec: float | None = None,
    use_triptych: bool = False,
) -> list[dict[str, Any]]:
    """Build an OpenAI-compatible multimodal chat payload for candidate vetting."""
    system_prompt = (
        "You are an expert time-domain astronomy assistant vetting transient alert cutouts: "
        "NEW (science image), REF (historical reference), and SUB (difference image = NEW - REF).\n"
        "Compare the exact center of NEW, REF, and SUB alongside the light curve summary:\n"
        "- clean_point_source = true: a compact, roughly circular bright source appears at the center of "
        "NEW and SUB (absent or much fainter in REF), consistent with a real astrophysical transient.\n"
        "- clean_point_source = false: the center of SUB shows pure background noise with no central source, "
        "a strong dark-bright dipole from a misaligned/saturated star, or a sharp single-pixel/linear artifact.\n"
        "- defects: list ONLY prominent artifacts affecting the central candidate from "
        '["hot_pixel", "saturation", "cosmic_ray", "bad_subtraction", "misalignment"], or [] if clean.\n'
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "clean_point_source": boolean,\n'
        '  "defects": array of strings,\n'
        '  "justification": string (1-2 concise technical sentences)\n'
        "}\n"
        "Do not output a numerical score or markdown commentary outside the JSON object."
    )

    coords_str = (
        f"RA={ra:.5f}, Dec={dec:.5f}"
        if (ra is not None and dec is not None)
        else "unknown"
    )
    drb_str = f"{drb:.4f}" if drb is not None else "unavailable"
    available_order = [t for t in REQUIRED_THUMBNAIL_TYPES if t in encoded_images]
    missing_order = [t for t in REQUIRED_THUMBNAIL_TYPES if t not in encoded_images]

    if use_triptych:
        missing_note = (
            f" Missing panels marked MISSING: {', '.join(missing_order)}."
            if missing_order
            else ""
        )
        cutout_instruction = (
            "Attached cutout image: single horizontal triptych [NEW | REF | SUB] "
            f"from left to right.{missing_note}"
        )
    else:
        cutout_instruction = f"Attached cutouts in order: {', '.join(available_order)}."

    user_text = (
        f"Candidate ID: {obj_id}\n"
        f"Coordinates: {coords_str}\n"
        f"Broker real-bogus score (drb): {drb_str}\n"
        f"Light curve summary: {photometry_summary}\n"
        f"Auto-annotations:\n{annotations_summary}\n\n"
        f"{cutout_instruction}"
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

    payload = {
        "model": target_model,
        "messages": messages,
        "temperature": llm_config.temperature,
        "max_tokens": llm_config.max_tokens,
    }

    response = requests.post(
        endpoint, headers=headers, json=payload, timeout=llm_config.timeout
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
    if not isinstance(content, str) or not content.strip():
        finish_reason = choices[0].get("finish_reason")
        reasoning_len = len(message.get("reasoning_content") or message.get("reasoning") or "")
        raise ValueError(
            f"Empty message content returned by VLM endpoint {endpoint} "
            f"(finish_reason={finish_reason}, reasoning_len={reasoning_len}, "
            f"max_tokens={llm_config.max_tokens})"
        )
    return content


def parse_model_response(raw_text: str) -> dict[str, Any]:
    """Parse and validate the model's JSON observations, ignoring any model-generated score."""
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

    justification = str(parsed.get("justification") or "").strip()
    if not justification:
        justification = (
            "Clean point source detected in difference image."
            if parsed["clean_point_source"]
            else "Potential instrumental or subtraction artifact detected."
        )

    return {
        "clean_point_source": parsed["clean_point_source"],
        "defects": filtered_defects,
        "justification": justification,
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


def scan_candidate(
    *,
    obj_id: str,
    thumbnails: list[Any] | dict[str, Any] | None,
    photometry: list[Any] | None = None,
    annotations: list[Any] | None = None,
    drb: float | None = None,
    ra: float | None = None,
    dec: float | None = None,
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
    """Run the end-to-end multimodal scanning pipeline on a single candidate."""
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

    photometry_summary = summarize_photometry(photometry)
    annotations_summary = summarize_annotations(annotations)
    messages = build_scanning_messages(
        obj_id=obj_id,
        encoded_images=encoded_images,
        photometry_summary=photometry_summary,
        annotations_summary=annotations_summary,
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

    return {
        "obj_id": obj_id,
        "score": scoring["score"],
        "drb": drb,
        "drb_available": scoring["drb_available"],
        "annotation_score": scoring["annotation_score"],
        "score_source": scoring["score_source"],
        "image_quality": scoring["image_quality"],
        "clean_point_source": observations["clean_point_source"],
        "defects": observations["defects"],
        "justification": observations["justification"],
        "suggested_action": scoring["suggested_action"],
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
            annotations=inputs.get("annotations"),
            drb=inputs.get("drb"),
            ra=inputs.get("ra"),
            dec=inputs.get("dec"),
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
    """Asynchronously load an Obj's thumbnails, photometry, annotations, and ACL-safe metadata."""
    from sqlalchemy.orm import selectinload

    from skyportal.models import (
        Annotation,
        Candidate,
        Filter,
        Group,
        Obj,
        Photometry,
        Source,
        Thumbnail,
    )

    obj = (
        await session.scalars(Obj.select(user_or_token).where(Obj.id == obj_id))
    ).first()
    if obj is None:
        return None

    thumbnails = (
        await session.scalars(
            Thumbnail.select(user_or_token).where(
                Thumbnail.obj_id == obj_id,
                Thumbnail.type.in_(REQUIRED_THUMBNAIL_TYPES),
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

    passed_filters: list[str] = []
    try:
        filter_names = (
            await session.scalars(
                Filter.select(user_or_token, columns=[Filter.name])
                .join(Candidate, Candidate.filter_id == Filter.id)
                .where(Candidate.obj_id == obj_id)
            )
        ).all()
        passed_filters = [str(name) for name in filter_names if name]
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
        saved_groups = [str(name) for name in group_names if name]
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

    serialized_photometry = [
        {
            "mjd": getattr(point, "mjd", None),
            "filter": getattr(point, "filter", None),
            "mag": getattr(point, "mag", None),
            "limiting_mag": getattr(point, "limiting_mag", None),
            "flux": getattr(point, "flux", None),
            "fluxerr": getattr(point, "fluxerr", None),
            "zp": getattr(point, "zp", None),
            "origin": getattr(point, "origin", None),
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
        for point in photometry
    ]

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

    return {
        "obj_id": obj.id,
        "ra": getattr(obj, "ra", None),
        "dec": getattr(obj, "dec", None),
        "drb": getattr(obj, "score", None),
        "thumbnails": serialized_thumbnails,
        "photometry": serialized_photometry,
        "annotations": serialized_annotations,
        "passed_filters": passed_filters,
        "saved_groups": saved_groups,
    }
