"""Unit tests for skyportal.utils.candidate_scanning (no PostgreSQL required)."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from skyportal.utils.candidate_scanning import (
    LLMProviderConfig,
    PrivacyViolationError,
    ScoringPolicy,
    compute_scan_score,
    detect_private_data,
    parse_model_response,
    scan_candidate,
    summarize_annotations,
    summarize_photometry,
)


def _make_png_bytes(color: tuple[int, int, int] = (120, 180, 220)) -> bytes:
    img = Image.new("RGB", (32, 32), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _load_sample_photometry() -> list[dict]:
    csv_path = Path("data/ZTF21aaqjmps_phot.csv")
    if not csv_path.exists():
        return [
            {"mjd": 60000.0, "mag": 20.1, "magerr": 0.1, "filter": "ztfg"},
            {"mjd": 60002.5, "mag": 18.6, "magerr": 0.05, "filter": "ztfg"},
            {"mjd": 60005.0, "mag": 19.0, "magerr": 0.07, "filter": "ztfr"},
        ]

    numeric_fields = ("mjd", "jd", "mag", "magerr", "limiting_mag", "flux", "fluxerr", "zp")
    rows: list[dict] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            cleaned = {
                k.strip(): (v.strip() if isinstance(v, str) else v)
                for k, v in raw_row.items()
                if k is not None
            }
            parsed_row: dict = {"filter": cleaned.get("filter") or "ztfg"}
            for field in numeric_fields:
                val = cleaned.get(field)
                parsed_row[field] = float(val) if val not in (None, "", "None", "nan") else None
            rows.append(parsed_row)
    return rows


def test_summarize_photometry_with_real_sample():
    phot = _load_sample_photometry()
    summary = summarize_photometry(phot)
    assert "detections" in summary
    assert "peak_mag=" in summary
    assert "amplitude=" in summary


def test_summarize_annotations():
    anns = [
        {"origin": "oracle_omni", "data": {"SNIa": 0.91, "AGN": 0.02}},
        {"origin": "gramma:KN-PRODUCTION-ZTF", "data": {"prob": 0.45}},
    ]
    summary = summarize_annotations(anns)
    assert "oracle_omni" in summary
    assert "SNIa=0.91" in summary
    assert "gramma:KN-PRODUCTION-ZTF" in summary


def test_parse_model_response_fenced_and_unknown_defects():
    raw = """```json
    {
      "clean_point_source": false,
      "defects": ["cosmic_ray", "hallucinated_defect", "bad_subtraction", "cosmic_ray"],
      "score": 0.99,
      "justification": "Sharp cosmic ray streak and dipole subtraction residual."
    }
    ```"""
    parsed = parse_model_response(raw)
    assert parsed["clean_point_source"] is False
    assert parsed["defects"] == ["cosmic_ray", "bad_subtraction"]
    assert "score" not in parsed


def test_parse_model_response_invalid_json():
    with pytest.raises(ValueError):
        parse_model_response("not valid json at all")


def test_compute_scan_score_with_and_without_drb():
    # With drb=0.9 and clean source -> 0.5*0.9 + 0.5*1.0 = 0.95 (save)
    res_with_drb = compute_scan_score(drb=0.9, clean_point_source=True, defects=[])
    assert res_with_drb["score"] == 0.95
    assert res_with_drb["suggested_action"] == "save"
    assert res_with_drb["drb_available"] is True

    # With drb=None (common on real Fritz alerts) and clean source -> renormalized to 1.0 (save)
    res_no_drb = compute_scan_score(drb=None, clean_point_source=True, defects=[])
    assert res_no_drb["score"] == 1.0
    assert res_no_drb["suggested_action"] == "save"
    assert res_no_drb["drb_available"] is False

    # With drb=None and unclean + 2 defects -> 0.2 - 0.30 = 0.0 (reject)
    res_bogus = compute_scan_score(
        drb=None, clean_point_source=False, defects=["hot_pixel", "saturation"]
    )
    assert res_bogus["score"] == 0.0
    assert res_bogus["suggested_action"] == "reject"


def test_scan_candidate_sends_three_images_and_ignores_model_score(tmp_path: Path):
    thumbs = []
    for idx, t_type in enumerate(("new", "ref", "sub")):
        p = tmp_path / f"{t_type}.png"
        p.write_bytes(_make_png_bytes((50 * idx, 100, 150)))
        thumbs.append({"type": t_type, "file_uri": str(p)})

    captured_messages: list[dict] = []

    def fake_model(messages: list[dict]) -> str:
        captured_messages.extend(messages)
        return json.dumps(
            {
                "clean_point_source": True,
                "defects": [],
                "score": 0.01,  # Must be ignored by deterministic scorer
                "justification": "Clean PSF source in science and difference images.",
            }
        )

    result = scan_candidate(
        obj_id="ZTF26test001",
        thumbnails=thumbs,
        photometry=_load_sample_photometry(),
        annotations=[{"origin": "oracle_omni", "data": {"SN": 0.88}}],
        drb=0.9,
        model_fn=fake_model,
    )

    user_parts = captured_messages[1]["content"]
    image_parts = [part for part in user_parts if part["type"] == "image_url"]
    assert len(image_parts) == 3
    assert result["score"] == 0.95
    assert result["suggested_action"] == "save"
    assert result["missing_images"] == []


def test_scan_candidate_fetches_remote_public_url_and_flags_missing():
    png_data = _make_png_bytes((200, 50, 50))
    mock_resp = MagicMock()
    mock_resp.content = png_data
    mock_resp.raise_for_status = MagicMock()

    thumbs = [
        {"type": "new", "public_url": "https://fritz.science/static/thumbnails/new.png"},
        {"type": "ref", "public_url": "https://fritz.science/static/thumbnails/ref.png"},
        # 'sub' intentionally missing
    ]

    with patch("skyportal.utils.candidate_scanning.requests.get", return_value=mock_resp):
        result = scan_candidate(
            obj_id="ZTF26test002",
            thumbnails=thumbs,
            drb=None,
            model_fn=lambda _: json.dumps(
                {
                    "clean_point_source": True,
                    "defects": [],
                    "justification": "Point source visible in new cutout.",
                }
            ),
        )

    assert result["missing_images"] == ["sub"]
    assert result["score"] == 1.0


def test_scan_candidate_raises_when_no_readable_images():
    with pytest.raises(ValueError, match="No readable cutout thumbnails"):
        scan_candidate(
            obj_id="ZTF26empty",
            thumbnails=[{"type": "new", "file_uri": "/nonexistent/path/new.png"}],
            model_fn=lambda _: "{}",
        )


def test_privacy_guard_blocks_external_endpoint_for_gramma(tmp_path: Path):
    p = tmp_path / "new.png"
    p.write_bytes(_make_png_bytes())

    is_priv, reasons = detect_private_data(
        annotations=[{"origin": "gramma:KN-PRODUCTION-ZTF"}]
    )
    assert is_priv is True
    assert any("gramma" in r.lower() for r in reasons)

    external_only_cfg = LLMProviderConfig(
        base_url="https://ellm.nrp-nautilus.io/v1",
        api_key="test-key",
        model="qwen2.5-vl",
        local_base_url=None,
        local_model=None,
    )

    with pytest.raises(PrivacyViolationError):
        scan_candidate(
            obj_id="ZTF26private",
            thumbnails=[{"type": "new", "file_uri": str(p)}],
            annotations=[{"origin": "gramma:KN-PRODUCTION-ZTF"}],
            llm_config=external_only_cfg,
        )