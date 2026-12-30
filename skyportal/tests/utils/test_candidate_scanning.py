"""Unit tests for skyportal.utils.candidate_scanning (no PostgreSQL required)."""

from __future__ import annotations

import base64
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
    call_multimodal_model,
    compute_scan_score,
    is_trusted_private_url,
    detect_private_data,
    extract_annotation_score,
    load_llm_config,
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

    numeric_fields = (
        "mjd",
        "jd",
        "mag",
        "magerr",
        "limiting_mag",
        "flux",
        "fluxerr",
        "zp",
    )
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
                parsed_row[field] = (
                    float(val) if val not in (None, "", "None", "nan") else None
                )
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

    # With drb=None and unclean + 1 defect (e.g. host subtraction residual) -> 0.35 - 0.10 = 0.25 (review)
    res_borderline = compute_scan_score(
        drb=None, clean_point_source=False, defects=["bad_subtraction"]
    )
    assert res_borderline["score"] == pytest.approx(0.25)
    assert res_borderline["suggested_action"] == "review"

    # With drb=None and unclean + 2 defects -> 0.35 - 0.20 = 0.15 (reject)
    res_bogus = compute_scan_score(
        drb=None, clean_point_source=False, defects=["hot_pixel", "saturation"]
    )
    assert res_bogus["score"] == pytest.approx(0.15)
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
        {
            "type": "new",
            "public_url": "https://fritz.science/static/thumbnails/new.png",
        },
        {
            "type": "ref",
            "public_url": "https://fritz.science/static/thumbnails/ref.png",
        },
        # 'sub' intentionally missing
    ]

    with patch(
        "skyportal.utils.candidate_scanning.requests.get", return_value=mock_resp
    ):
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
        base_url="https://api.openai.com/v1",
        api_key="test-key",
        model="gpt-4o",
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


def test_scan_candidate_triptych_mode_and_missing_tile(tmp_path: Path):
    thumbs = []
    for idx, t_type in enumerate(("new", "sub")):  # 'ref' intentionally omitted
        p = tmp_path / f"{t_type}.png"
        p.write_bytes(_make_png_bytes((60 * idx, 140, 200)))
        thumbs.append({"type": t_type, "file_uri": str(p)})

    captured_messages: list[dict] = []

    def fake_model(messages: list[dict]) -> str:
        captured_messages.extend(messages)
        return json.dumps(
            {
                "clean_point_source": True,
                "defects": [],
                "justification": "Point source visible in NEW and SUB panels.",
            }
        )

    result = scan_candidate(
        obj_id="ZTF26triptych01",
        thumbnails=thumbs,
        drb=0.8,
        model_fn=fake_model,
        use_triptych=True,
    )

    user_parts = captured_messages[1]["content"]
    text_part = next(part["text"] for part in user_parts if part["type"] == "text")
    image_parts = [part for part in user_parts if part["type"] == "image_url"]

    assert "[NEW | REF | SUB]" in text_part
    assert "Missing panels marked MISSING: ref" in text_part
    assert len(image_parts) == 1

    data_uri = image_parts[0]["image_url"]["url"]
    raw_png = base64.b64decode(data_uri.split(",", 1)[1])
    with Image.open(io.BytesIO(raw_png)) as composite:
        assert composite.size == (352, 134)

    assert result["missing_images"] == ["ref"]
    assert result["score"] == 0.9
    assert result["suggested_action"] == "save"


def test_extract_annotation_score_and_fallback_scoring():
    # 1. Classifier probability extraction when drb is absent
    anns_transient = [
        {"origin": "oracle_omni", "data": {"Transient": 0.92, "SN-Ia": 0.81}},
        {
            "origin": "JPL-sbident",
            "data": {"sb_offset_arcsec": 145.0, "sb_n_matches": 1},
        },
    ]
    ann_score, signals = extract_annotation_score(anns_transient)
    assert ann_score == 0.92
    assert any("oracle_omni:Transient=0.920" in s for s in signals)

    scored = compute_scan_score(
        drb=None,
        clean_point_source=True,
        defects=[],
        annotations=anns_transient,
    )
    # 0.5 * 0.92 + 0.5 * 1.0 = 0.96 -> save
    assert scored["score"] == 0.96
    assert scored["score_source"] == "annotations+image"
    assert scored["suggested_action"] == "save"

    # 2. Solar system asteroid close match penalizes prior score
    anns_asteroid = [
        {"origin": "oracle_omni", "data": {"Transient": 0.60}},
        {"origin": "JPL-sbident", "data": {"sb_offset_arcsec": 1.8, "sb_n_matches": 1}},
    ]
    ast_score, ast_signals = extract_annotation_score(anns_asteroid)
    assert ast_score == 0.2
    assert any("sb_offset=1.80arcsec" in s for s in ast_signals)


def test_load_llm_config_timeout_precedence(monkeypatch):
    monkeypatch.delenv("SCANNING_LLM_TIMEOUT", raising=False)

    # 1. Default fallback when neither env nor config specifies a timeout
    cfg_default = load_llm_config({"app.assistant": {}})
    assert cfg_default.timeout == 360.0

    # 2. Falls back to app.assistant.request_timeout when scanning_timeout is absent
    cfg_req = load_llm_config({"app.assistant": {"request_timeout": 300}})
    assert cfg_req.timeout == 300.0

    # 3. Prefers app.assistant.scanning_timeout over request_timeout
    cfg_scan = load_llm_config(
        {"app.assistant": {"request_timeout": 300, "scanning_timeout": 420}}
    )
    assert cfg_scan.timeout == 420.0

    # 4. SCANNING_LLM_TIMEOUT env var takes highest priority
    monkeypatch.setenv("SCANNING_LLM_TIMEOUT", "180")
    cfg_env = load_llm_config(
        {"app.assistant": {"request_timeout": 300, "scanning_timeout": 420}}
    )
    assert cfg_env.timeout == 180.0


def test_private_data_allows_trusted_nrp_https_and_blocks_untrusted():
    assert is_trusted_private_url("http://localhost:11434/v1") is True
    assert is_trusted_private_url("https://ellm.nrp-nautilus.io/v1") is True
    assert is_trusted_private_url("http://ellm.nrp-nautilus.io/v1") is False
    assert is_trusted_private_url("https://api.openai.com/v1") is False

    nrp_cfg = LLMProviderConfig(
        base_url="https://ellm.nrp-nautilus.io/v1",
        api_key="nrp-secret-key",
        model="qwen2.5-vl",
        local_base_url=None,
        local_model=None,
    )
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"choices": [{"message": {"content": "ok"}}]}

    with patch("skyportal.utils.candidate_scanning.requests.post", return_value=mock_resp) as mock_post:
        out = call_multimodal_model(
            [{"role": "user", "content": "test"}],
            llm_config=nrp_cfg,
            is_private=True,
        )

    assert out == "ok"
    mock_post.assert_called_once()
    called_url = mock_post.call_args.args[0]
    called_headers = mock_post.call_args.kwargs["headers"]
    assert called_url == "https://ellm.nrp-nautilus.io/v1/chat/completions"
    assert called_headers["Authorization"] == "Bearer nrp-secret-key"

    http_nrp_cfg = LLMProviderConfig(
        base_url="http://ellm.nrp-nautilus.io/v1",
        api_key="nrp-secret-key",
        model="qwen2.5-vl",
        local_base_url=None,
        local_model=None,
    )
    with pytest.raises(PrivacyViolationError):
        call_multimodal_model(
            [{"role": "user", "content": "test"}],
            llm_config=http_nrp_cfg,
            is_private=True,
        )


def test_kilonova_triage_photometry_first_and_tags(tmp_path: Path):
    """Ensure Kilonova triage prioritizes photometry/context and parses tag + phenomenon."""
    from skyportal.utils.candidate_scanning import (
        summarize_astrophysical_context,
        summarize_photometry,
    )

    thumbs = []
    for t in ("new", "ref", "sub"):
        fpath = tmp_path / f"{t}.png"
        from PIL import Image
        Image.new("RGB", (64, 64), (120, 120, 120)).save(fpath)
        thumbs.append({"type": t, "file_uri": str(fpath)})

    photometry = [
        {"mjd": 60000.0, "filter": "ztfg", "limiting_mag": 20.8},
        {"mjd": 60001.0, "filter": "ztfg", "mag": 19.2, "magerr": 0.08, "instrument_name": "ZTF"},
        {"mjd": 60001.1, "filter": "ztfr", "mag": 19.1, "magerr": 0.07, "instrument_name": "ZTF"},
        {"mjd": 60003.0, "filter": "ztfg", "mag": 20.6, "magerr": 0.12, "instrument_name": "ZTF"},
        {"mjd": 60003.1, "filter": "ztfr", "mag": 19.8, "magerr": 0.09, "instrument_name": "ZTF"},
    ]
    phot_summary = summarize_photometry(
        photometry,
        photstats=[{"rise_rate": 0.5, "decay_rate": -0.7, "time_to_non_detection": 1.0}],
        dm=35.5,
    )
    assert "Pre-detection limits:" in phot_summary
    assert "Color evolution:" in phot_summary
    assert "est_peak_abs_mag=" in phot_summary
    assert "PhotStats:" in phot_summary

    ctx_summary = summarize_astrophysical_context(
        gal_lat=45.0,
        passed_filters=["KN-PRODUCTION-ZTF", "GCN-GRAMMA-ZTF"],
        redshift=0.03,
        dm=35.5,
    )
    assert "active_KN=[KN-PRODUCTION-ZTF]" in ctx_summary
    assert "other_filters=[GCN-GRAMMA-ZTF]" in ctx_summary

    captured_messages = []

    def fake_model(messages):
        captured_messages.append(messages)
        return json.dumps(
            {
                "recommended_tag": "Icare",
                "likely_phenomenon": "Kilonova candidate",
                "confidence": "high",
                "clean_point_source": True,
                "defects": [],
                "key_evidence": [
                    "Rapid g-band fade (+0.70 mag/d) with rapid g-r reddening.",
                    "Tight 1.0 d pre-detection upper limit (>20.8 mag) and active KN-PRODUCTION-ZTF filter.",
                ],
                "justification": "Fast fading and reddening extragalactic transient consistent with a kilonova.",
                "scanner_comment": "[Icare | Kilonova candidate] Fast g-band fade +0.7 mag/d, rapid reddening, tight 1d limit.",
            }
        )

    res = scan_candidate(
        obj_id="ZTF26fastkn",
        thumbnails=thumbs,
        photometry=photometry,
        passed_filters=["KN-PRODUCTION-ZTF"],
        gal_lat=45.0,
        dm=35.5,
        model_fn=fake_model,
        use_triptych=True,
    )
    assert res["recommended_tag"] == "Icare"
    assert res["likely_phenomenon"] == "Kilonova candidate"
    assert res["confidence"] == "high"
    assert res["suggested_action"] == "save"
    assert res["score"] == 0.95
    assert res["score_source"] == "kilonova_triage"
    assert len(res["key_evidence"]) == 2
    assert res["scanner_comment"].startswith("[Icare | Kilonova candidate]")
    # Ensure photometry & context sections precede cutouts in user message
    user_txt = captured_messages[0][1]["content"][0]["text"]
    assert user_txt.index("PHOTOMETRY") < user_txt.index("CUTOUTS")


def test_non_thinking_flag_passed_to_vlm(monkeypatch):
    """Verify enable_thinking=False is sent by default to avoid reasoning token exhaustion."""
    from skyportal.utils.candidate_scanning import (
        LLMProviderConfig,
        call_multimodal_model,
    )

    captured_payload = {}

    class DummyResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"clean_point_source": true, "defects": []}'},
                    }
                ]
            }

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_payload.update(json or {})
        return DummyResp()

    monkeypatch.setattr("skyportal.utils.candidate_scanning.requests.post", fake_post)
    cfg = LLMProviderConfig(
        base_url="https://ellm.nrp-nautilus.io/v1",
        api_key="test-key",
        model="qwen4-35b-a3b",
        thinking=False,
    )
    call_multimodal_model(
        [{"role": "user", "content": "hi"}], llm_config=cfg, is_private=True
    )
    assert captured_payload.get("chat_template_kwargs") == {"enable_thinking": False}


def test_summarize_photometry_harmonizes_photstat_sign_convention():
    """Ensure SkyPortal PhotStat rates (-dmag/dt) are converted to dmag/dt (+ fading, - brightening)."""
    photometry = [
        {"mjd": 60000.0, "filter": "ztfg", "mag": 20.0, "magerr": 0.08},
        {"mjd": 60002.0, "filter": "ztfg", "mag": 18.0, "magerr": 0.05},
        {"mjd": 60004.0, "filter": "ztfg", "mag": 19.4, "magerr": 0.07},
    ]
    # SkyPortal PhotStat formulas:
    # rise_rate = -(18.0 - 20.0) / (60002 - 60000) = +1.0 (brightening)
    # decay_rate = -(18.0 - 19.4) / (60002 - 60004) = -0.7 (fading)
    summary = summarize_photometry(
        photometry,
        photstats=[{"rise_rate": 1.0, "decay_rate": -0.7}],
    )
    assert "post_peak_fade=+0.70 mag/d" in summary
    assert "rise_dmag_dt=-1.000 mag/d" in summary
    assert "decay_dmag_dt=+0.700 mag/d" in summary
    assert "(dmag/dt: + fading, - brightening)" in summary


def test_call_multimodal_model_sends_json_object_and_falls_back():
    """Verify response_format=json_object is sent and gracefully retried on HTTP 400."""
    from skyportal.utils.candidate_scanning import call_multimodal_model

    cfg = LLMProviderConfig(
        base_url="https://ellm.nrp-nautilus.io/v1",
        api_key="test-key",
        model="qwen4-35b-a3b",
    )
    bad_resp = MagicMock(status_code=400)
    ok_resp = MagicMock(status_code=200)
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": '{"clean_point_source": true}'}}]
    }

    with patch(
        "skyportal.utils.candidate_scanning.requests.post",
        side_effect=[bad_resp, ok_resp],
    ) as mock_post:
        out = call_multimodal_model(
            [{"role": "user", "content": "test"}],
            llm_config=cfg,
            is_private=True,
        )

    assert out == '{"clean_point_source": true}'
    assert mock_post.call_count == 2
    first_payload = mock_post.call_args_list[0].kwargs["json"]
    second_payload = mock_post.call_args_list[1].kwargs["json"]
    assert first_payload["response_format"] == {"type": "json_object"}
    assert "response_format" not in second_payload


def test_parse_model_response_phenomenon_word_boundaries():
    """Ensure AGN/CV wording is not misclassified as Supernova via substring matches."""
    payload = json.dumps(
        {
            "key_evidence": ["Nuclear persistent flare."],
            "clean_point_source": True,
            "defects": [],
            "justification": "Non-SN nuclear variability consistent with an AGN flare.",
            "likely_phenomenon": "Non-SN AGN flare",
            "recommended_tag": "notIcare",
            "confidence": "high",
            "scanner_comment": "[notIcare | AGN / Nuclear] Nuclear erratic flare.",
        }
    )
    parsed = parse_model_response(payload)
    assert parsed["likely_phenomenon"] == "AGN / Nuclear"
    assert parsed["recommended_tag"] == "notIcare"


def test_summarize_photometry_filters_low_snr_forced_phot():
    """Ensure low-SNR forced photometry noise (SNR < 3 / magerr > 0.362) is demoted to upper limits."""
    phot = [
        {"mjd": 60500.0, "filter": "lsstr", "mag": 32.67, "magerr": 1969.2, "snr": 0.0005, "limiting_mag": 24.5},
        {"mjd": 60501.0, "filter": "lsstr", "mag": 19.24, "magerr": 0.45, "snr": 2.41, "limiting_mag": 23.8},
        {"mjd": 60502.0, "filter": "lssti", "mag": 20.16, "magerr": 0.20, "snr": 5.47},
        {"mjd": 60504.0, "filter": "lssti", "mag": 20.40, "magerr": 0.18, "snr": 6.0},
    ]
    summary = summarize_photometry(phot)
    assert "2 detections (2 upper limits)" in summary
    assert "32.67" not in summary
    assert "19.24" not in summary


def test_summarize_annotations_suppresses_distant_jpl_sbident():
    """Ensure distant JPL-sbident matches (>= 15 arcsec) hide unrelated asteroid names."""
    anns = [
        {
            "origin": "JPL-sbident",
            "data": {"sb_n_matches": 1, "sb_name": "126752 (2002 DR3)", "sb_offset_arcsec": 336, "sb_magnitude": 20},
        },
        {
            "origin": "JPL-sbident",
            "data": {"sb_n_matches": 1, "sb_name": "99999 (2020 AB)", "sb_offset_arcsec": 1.4, "sb_magnitude": 19.5},
        },
    ]
    summary = summarize_annotations(anns)
    assert "126752" not in summary
    assert "no close Solar System match" in summary
    assert "CLOSE SOLAR SYSTEM MATCH" in summary
    assert "99999 (2020 AB)" in summary
