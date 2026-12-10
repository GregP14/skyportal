"""Second-pass scan of a candidate: the LLM reads the images, the code scores."""

import base64
import json
import math
import mimetypes
import re
from pathlib import Path

import requests

from .assistant import chat_payload

IMAGE_TYPES = ("new", "ref", "sub")
DEFECTS = ("hot_pixel", "saturation", "cosmic_ray", "bad_subtraction", "misalignment")

# Score = W_DRB * drb + (1 - W_DRB) * image quality. To be tuned with an astronomer.
W_DRB = 0.5
CLEAN_QUALITY = 1.0
UNCLEAR_QUALITY = 0.2
DEFECT_PENALTY = 0.15
SAVE_ABOVE = 0.75
REJECT_BELOW = 0.35

PROMPT = """You help an astronomer scan transient candidates. You get the new, \
reference and difference (sub) cutouts of one alert, a light-curve summary and the \
broker's real/bogus score (drb). Judge only what you see; do not give a probability.

Answer with one JSON object and nothing else:
{"clean_point_source": true or false,
 "defects": [any of "hot_pixel", "saturation", "cosmic_ray", "bad_subtraction", "misalignment"],
 "justification": "two sentences at most"}

clean_point_source is true only if the sub image shows a single point-like source at \
its center with no residual pattern."""


class ScanError(Exception):
    """A scan that cannot be completed; the message is safe to show the user."""


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def encode_image(path):
    """A data URL for the image at `path`, or None if it cannot be read."""
    try:
        data = Path(path).read_bytes()
    except (OSError, TypeError):
        return None
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def summarize_light_curve(points):
    """Short facts about a light curve, from points {mjd, filter, mag}.

    Uses the filter with the most detections so mixed bands do not blur the peak.
    """
    detections = [p for p in points if _finite(p.get("mag")) and _finite(p.get("mjd"))]
    if not detections:
        return {"n_detections": 0}
    counts = {}
    for p in detections:
        counts[p["filter"]] = counts.get(p["filter"], 0) + 1
    main = max(counts, key=counts.get)
    series = sorted((p for p in detections if p["filter"] == main), key=lambda p: p["mjd"])
    peak = min(series, key=lambda p: p["mag"])
    first, last = series[0], series[-1]
    return {
        "n_detections": len(detections),
        "filters": sorted(counts),
        "main_filter": main,
        "span_days": round(last["mjd"] - first["mjd"], 2),
        "peak_mag": round(peak["mag"], 2),
        "days_first_to_peak": round(peak["mjd"] - first["mjd"], 2),
        "days_peak_to_last": round(last["mjd"] - peak["mjd"], 2),
        "amplitude_mag": round(max(p["mag"] for p in series) - peak["mag"], 2),
        "last_minus_peak_mag": round(last["mag"] - peak["mag"], 2),
    }


def build_messages(drb, light_curve, images):
    """The chat messages: the prompt, then facts and the images that exist."""
    missing = [t for t in IMAGE_TYPES if t not in images]
    text = f"drb (broker real/bogus score, 0-1): {drb}\nLight curve: {json.dumps(light_curve)}"
    if missing:
        text += f"\nMissing cutouts: {', '.join(missing)}."
    content = [{"type": "text", "text": text}]
    for image_type in IMAGE_TYPES:
        if image_type in images:
            content.append({"type": "text", "text": f"{image_type} image:"})
            content.append({"type": "image_url", "image_url": {"url": images[image_type]}})
    return [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": content},
    ]


def call_llm(messages, cfg):
    """One chat-completions call to the model configured under app.assistant."""
    headers = {"Content-Type": "application/json"}
    if cfg.get("api_key"):
        headers["Authorization"] = f"Bearer {cfg['api_key']}"
    payload = chat_payload(cfg.get("model") or "", messages, [])
    try:
        response = requests.post(
            f"{cfg['base_url'].rstrip('/')}/chat/completions",
            headers=headers,
            json=payload,
            timeout=cfg.get("request_timeout") or 120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except (requests.exceptions.RequestException, KeyError, IndexError, ValueError) as exc:
        raise ScanError(f"The model request failed: {exc}") from exc


def parse_answer(text):
    """The model's observations, with anything outside the expected shape dropped."""
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        raw = json.loads(match.group(0))
    except (AttributeError, ValueError):
        raw = None
    if not isinstance(raw, dict):
        raise ScanError("The model did not return a valid JSON answer.")
    defects = raw.get("defects")
    defects = defects if isinstance(defects, list) else []
    return {
        "clean_point_source": raw.get("clean_point_source") is True,
        "defects": sorted({d for d in defects if d in DEFECTS}),
        "justification": str(raw.get("justification") or "").strip(),
    }


def compute_score(drb, answer):
    """The final score, from drb and the model's observations. The model gives no number."""
    quality = CLEAN_QUALITY if answer["clean_point_source"] else UNCLEAR_QUALITY
    quality = min(1.0, max(0.0, quality - DEFECT_PENALTY * len(answer["defects"])))
    score = quality if not _finite(drb) else W_DRB * drb + (1 - W_DRB) * quality
    return round(min(1.0, max(0.0, score)), 3)


def suggest_action(score):
    if score >= SAVE_ABOVE:
        return "save"
    if score < REJECT_BELOW:
        return "reject"
    return "review"


def scan(inputs, assistant_cfg, llm=call_llm):
    """Scan one candidate. `inputs` comes from `load_candidate_inputs`."""
    images = {}
    for image_type, path in inputs["images"].items():
        if url := encode_image(path):
            images[image_type] = url
    if not images:
        raise ScanError("No readable new, ref or sub thumbnail for this candidate.")

    drb = inputs["drb"]
    light_curve = summarize_light_curve(inputs["points"])
    answer = parse_answer(llm(build_messages(drb, light_curve, images), assistant_cfg))
    score = compute_score(drb, answer)
    return {
        "obj_id": inputs["obj_id"],
        "score": score,
        "drb": drb if _finite(drb) else None,
        "defects": answer["defects"],
        "justification": answer["justification"],
        "suggested_action": suggest_action(score),
        "missing_images": [t for t in IMAGE_TYPES if t not in images],
    }


async def load_candidate_inputs(session, obj_id, user_or_token):
    """The images, light curve and drb of an object, or None if it is not visible."""
    from ..models import Obj, Photometry, Thumbnail

    obj = await session.scalar(Obj.select(user_or_token).where(Obj.id == obj_id))
    if obj is None:
        return None

    thumbnails = await session.scalars(
        Thumbnail.select(user_or_token).where(
            Thumbnail.obj_id == obj_id, Thumbnail.type.in_(IMAGE_TYPES)
        )
    )
    latest = {}
    for t in thumbnails:
        if t.file_uri and (t.type not in latest or t.created_at > latest[t.type].created_at):
            latest[t.type] = t

    photometry = await session.scalars(
        Photometry.select(user_or_token)
        .where(Photometry.obj_id == obj_id)
        .order_by(Photometry.mjd)
    )
    points = [
        {"mjd": p.mjd, "filter": p.filter, "mag": p.mag if p.flux is not None else None}
        for p in photometry
    ]
    return {
        "obj_id": obj.id,
        "drb": obj.score,
        "images": {image_type: t.file_uri for image_type, t in latest.items()},
        "points": points,
    }