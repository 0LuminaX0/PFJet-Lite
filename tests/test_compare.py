"""The noise rule (pfjetlite.ssd.compare): selection of the best val epoch, the band, and the per-class differences."""
from __future__ import annotations

import json

import pytest

from pfjetlite.ssd.compare import NOISE_MAP, compare, eval_score, val_score, verdict


def write_run(tmp_path, name, maps, select_extra=None):
    d = tmp_path / name
    d.mkdir()
    rows = []
    for e, m in enumerate(maps):
        rows.append({"epoch": e, "train_loss": 1.0,
                     "val_map_std": m, "val_ap_std": {"ap_top": m - 0.01, "ap_V": m + 0.01, "ap_H": m, "map": m}})
    rows.insert(1, {"epoch": 99, "train_loss": 1.0})  # an epoch without validation is ignored
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return d


def test_verdict_band_is_d11():
    assert NOISE_MAP == 0.005
    assert verdict(0.0049) == verdict(-0.0049) == "no measurable effect"
    assert verdict(0.005) == "better" and verdict(-0.005) == "worse"


def test_val_score_takes_the_best_and_earliest_epoch(tmp_path):
    s = val_score(write_run(tmp_path, "r", [0.80, 0.91, 0.91, 0.85]))
    assert (s.epoch, s.map, s.source) == (1, 0.91, "val")
    assert s.ap == pytest.approx({"top": 0.90, "V": 0.92, "H": 0.91})


def test_compare_against_the_reference_mean(tmp_path):
    refs = [val_score(write_run(tmp_path, f"base-s{i}", [0.90 + 0.002 * i])) for i in range(3)]  # mean 0.902
    cands = [val_score(write_run(tmp_path, n, [m])) for n, m in (("same", 0.905), ("worse", 0.895), ("better", 0.910))]
    out = compare(cands, refs)
    assert out["reference"]["map_mean"] == pytest.approx(0.902)
    assert out["reference"]["map_std"] == pytest.approx(0.002)
    got = {r["run"]: (round(r["delta"], 4), r["verdict"]) for r in out["candidates"]}
    assert got == {"same": (0.003, "no measurable effect"), "worse": (-0.007, "worse"), "better": (0.008, "better")}
    assert out["candidates"][0]["delta_ap"]["top"] == pytest.approx(0.003)


def test_eval_score_reads_the_standard_ap(tmp_path):
    d = tmp_path / "r" / "eval"
    d.mkdir(parents=True)
    std = {"ap_top": 0.89, "ap_V": 0.92, "ap_H": 0.91, "map": 0.9067}
    theirs = {"ap_top": 0.85, "ap_V": 0.86, "ap_H": 0.85, "map": 0.853}
    (d / "best-test.json").write_text(json.dumps({"epoch": 82, "scores": {"softmax": {"ap": {
        "once+recall+area": std, "pfjet+score0+pfjet11": theirs}}}}))
    s = eval_score(tmp_path / "r", "test")
    assert (s.epoch, s.map, s.source) == (82, 0.9067, "test")
    assert s.ap["V"] == 0.92


def test_no_reference_is_an_error(tmp_path):
    with pytest.raises(ValueError):
        compare([val_score(write_run(tmp_path, "r", [0.9]))], [])
