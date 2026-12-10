"""Candidate scan: the model's observations in, a code-computed score out."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skyportal.utils.candidate_scanning import (
    ScanError,
    compute_score,
    parse_answer,
    scan,
    summarize_light_curve,
    suggest_action,
)

DATA = Path(__file__).parents[3] / "data" / "ZTF21aaqjmps_phot.csv"
CLEAN = {"clean_point_source": True, "defects": []}


def _points():
    df = pd.read_csv(DATA)
    df = df[df.flux > 0]
    mags = df.zp - 2.5 * np.log10(df.flux)
    return [
        {"mjd": m, "filter": f, "mag": g}
        for m, f, g in zip(df.mjd, df["filter"], mags)
    ]


def _images(tmp_path, types=("new", "ref", "sub")):
    paths = {}
    for image_type in types:
        path = tmp_path / f"{image_type}.png"
        Image.new("L", (63, 63), 10).save(path)
        paths[image_type] = str(path)
    return paths


def _inputs(tmp_path, drb=0.9, types=("new", "ref", "sub")):
    return {
        "obj_id": "ZTF21aaqjmps",
        "drb": drb,
        "images": _images(tmp_path, types),
        "points": _points(),
    }


def _fake_llm(answer, seen=None):
    def llm(messages, cfg):
        if seen is not None:
            seen.append(messages)
        return answer if isinstance(answer, str) else json.dumps(answer)

    return llm


def test_light_curve_summary_from_ztf_file():
    summary = summarize_light_curve(_points())
    assert summary["n_detections"] > 10
    assert summary["main_filter"] in summary["filters"]
    assert summary["amplitude_mag"] > 0
    assert summarize_light_curve([]) == {"n_detections": 0}


def test_parse_answer_strips_fences_and_unknown_defects():
    text = '```json\n{"clean_point_source": true, "defects": ["hot_pixel", "ufo"], "justification": " ok "}\n```'
    assert parse_answer(text) == {
        "clean_point_source": True,
        "defects": ["hot_pixel"],
        "justification": "ok",
    }


def test_parse_answer_rejects_garbage():
    with pytest.raises(ScanError):
        parse_answer("I think it is real.")


def test_score_is_computed_by_code():
    assert compute_score(0.9, CLEAN) == pytest.approx(0.95)
    bad = {"clean_point_source": False, "defects": ["hot_pixel", "cosmic_ray"]}
    assert compute_score(0.9, bad) == pytest.approx(0.45)
    assert compute_score(None, CLEAN) == 1.0
    assert suggest_action(0.95) == "save"
    assert suggest_action(0.5) == "review"
    assert suggest_action(0.1) == "reject"


def test_scan_ignores_a_score_given_by_the_model(tmp_path):
    answer = {**CLEAN, "score": 0.01, "justification": "Clean source."}
    result = scan(_inputs(tmp_path), {}, llm=_fake_llm(answer))
    assert result["score"] == pytest.approx(0.95)
    assert result["suggested_action"] == "save"
    assert result["justification"] == "Clean source."
    assert result["missing_images"] == []


def test_scan_sends_the_three_images(tmp_path):
    seen = []
    scan(_inputs(tmp_path), {}, llm=_fake_llm(CLEAN, seen))
    content = seen[0][1]["content"]
    assert [c["type"] for c in content].count("image_url") == 3


def test_scan_reports_a_missing_image(tmp_path):
    inputs = _inputs(tmp_path, types=("new", "sub"))
    result = scan(inputs, {}, llm=_fake_llm(CLEAN))
    assert result["missing_images"] == ["ref"]


def test_scan_without_any_image_fails(tmp_path):
    inputs = _inputs(tmp_path, types=())
    with pytest.raises(ScanError):
        scan(inputs, {}, llm=_fake_llm(CLEAN))