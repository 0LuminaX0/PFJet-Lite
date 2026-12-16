"""The hardware package of a trained run (pfjetlite.ssd.deploy, scripts/compress_for_fpga.py).

Needs KERAS_BACKEND=torch; scripts/run_tests.py runs this file in its torch session. The networks are narrow (8
channels) so the full 340 x 360 input stays fast."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = [
    pytest.mark.pquant,
    pytest.mark.skipif(os.environ.get("KERAS_BACKEND") != "torch", reason="run with KERAS_BACKEND=torch (scripts/run_tests.py)"),
    pytest.mark.skipif(importlib.util.find_spec("pquant") is None, reason="PQuantML not installed"),
]

ROOT = Path(__file__).resolve().parents[1]
BASE = ["model.widths=[8,8,8,8,8,8,8,8,8,8,8]", "model.act=relu", "model.l2norm=false", "data.norm=log1p",
        "compress.enabled=true", "compress.scale=float", "run.amp=fp32"]


def trained(overrides=(), seed=0):
    """A compressed run's model, calibrated on random images, with its config."""
    from pfjetlite.models.ssd_pq import calibrate
    from pfjetlite.models.ssd_torch import INPUT_SHAPE
    from pfjetlite.ssd.config import load_ssd_config
    from pfjetlite.ssd.train import build_model

    torch.manual_seed(seed)
    cfg = load_ssd_config(None, BASE + list(overrides))
    model = build_model(cfg, torch.device("cpu"), from_checkpoint=True, log=lambda s: None)
    g = torch.Generator().manual_seed(seed + 1)
    calibrate(model, [torch.rand(2, *INPUT_SHAPE, generator=g) for _ in range(2)], torch.device("cpu"))
    return model.eval(), cfg


def save_run(fake_ssd_run, tmp_path, model, cfg, name="run", checkpoint="best", extra=None):
    from pfjetlite.ssd.train import stage_state

    return fake_ssd_run(tmp_path / name, cfg, model, checkpoint, {"pq_stage": stage_state(model), **(extra or {})})


def inputs(n=2, seed=3):
    from pfjetlite.models.ssd_torch import INPUT_SHAPE

    return torch.rand(n, *INPUT_SHAPE, generator=torch.Generator().manual_seed(seed))


def test_the_package_is_the_final_network_and_reloads_to_the_same_outputs(tmp_path, fake_ssd_run):
    from pquant.core.torch.layers import apply_final_compression

    from pfjetlite.ssd.cost import cost_report
    from pfjetlite.ssd.deploy import checkpoint_of, final_model, outputs, write_package
    from pfjetlite.ssd.train import load_ssd_checkpoint

    model, cfg = trained(["compress.group_weight_bits=[8,4,4,4,4,8,8,8,8,8]"])
    run = save_run(fake_ssd_run, tmp_path, model, cfg)
    path = checkpoint_of(run)
    assert path == run / "checkpoints" / "best.pt"
    final, fcfg, notes = final_model(path)
    assert notes["final_compression"] == "applied" and notes["epoch"] == 3 and "channels" not in notes

    expected, _ = load_ssd_checkpoint(path, torch.device("cpu"))  # the same steps, by hand
    apply_final_compression(expected)
    x = inputs()
    ref = outputs(expected, x)
    for k, v in outputs(final, x).items():
        np.testing.assert_array_equal(v, ref[k])

    out = tmp_path / "pkg"
    summary = write_package(final, fcfg, notes, x, out)
    assert sorted(p.name for p in out.iterdir()) == ["README.md", "config.yaml", "layers.json", "model_final.pt",
                                                     "reference.npz", "weights.npz"]
    torch.load(out / "model_final.pt", weights_only=True)  # plain tensors and values only
    back, _ = load_ssd_checkpoint(out / "model_final.pt", torch.device("cpu"))
    saved = np.load(out / "reference.npz")
    np.testing.assert_array_equal(saved["x"], x.numpy())
    for k, v in outputs(back, torch.from_numpy(saved["x"])).items():
        np.testing.assert_array_equal(v, saved[k])

    table = json.loads((out / "layers.json").read_text(encoding="utf-8"))
    cost = cost_report(final)
    assert table["total"]["bops"] == pytest.approx(cost["total"]["bops"])
    assert [r["layer"] for r in table["layers"]] == [r["layer"] for r in cost["layers"]]
    assert summary["reference"]["outputs"] == {k: list(v.shape) for k, v in ref.items()}
    stem, b1 = table["layers"][0], next(r for r in table["layers"] if r["layer"].startswith("backbone.2"))
    assert stem["weight_bits"] == 8 and b1["weight_bits"] == 4  # the group bits reach the package
    w = np.load(out / "weights.npz")
    assert {f"{r['layer']}.weight" for r in table["layers"]} <= set(w.files)
    first = table["layers"][0]["layer"]
    assert w[f"{first}.weight"].shape == tuple(table["layers"][0]["shape"])
    assert w[f"{first}.weight_kif"].shape[0] == 3
    text = (out / "README.md").read_text(encoding="utf-8")
    assert "weights per group: stem 8, b1 4, b2 4, b3 4, b4 4, b5 8" in text and "no channels to remove" in text


def test_a_final_checkpoint_is_not_compressed_again(tmp_path, fake_ssd_run):
    from pquant.core.torch.layers import apply_final_compression

    from pfjetlite.ssd.deploy import final_model, outputs

    model, cfg = trained()
    x = inputs()
    apply_final_compression(model)
    ref = outputs(model, x)
    run = save_run(fake_ssd_run, tmp_path, model, cfg, checkpoint="final", extra={"final_compression": {"epoch": 3}})
    final, _, notes = final_model(run / "checkpoints" / "final.pt")
    assert notes["final_compression"] == "already in the checkpoint"
    for k, v in outputs(final, x).items():
        np.testing.assert_array_equal(v, ref[k])


def test_a_pruned_run_loses_its_dead_channels_and_keeps_its_outputs(tmp_path, fake_ssd_run):
    from pquant.core.torch.layers import apply_final_compression

    from pfjetlite.ssd.deploy import final_model, outputs

    model, cfg = trained(["compress.pruning=pdp", "compress.sparsity=0.5", "compress.pretraining_epochs=1"])
    pruned = [m for m in model.modules() if getattr(m, "enable_pruning", False)]
    assert pruned
    with torch.no_grad():
        for m in pruned:
            m.pruning_layer.mask[[1, 5]] = 0.0
    run = save_run(fake_ssd_run, tmp_path, model, cfg)
    x = inputs()
    apply_final_compression(model)
    ref = outputs(model, x)
    final, fcfg, notes = final_model(run / "checkpoints" / "best.pt")
    ch = notes["channels"]
    assert sum(ch["widths"]) < sum(ch["widths_before"]) and list(fcfg.model.widths) == ch["widths"]
    assert fcfg.compress.pruning is None
    for k, v in outputs(final, x).items():
        np.testing.assert_array_equal(v, ref[k])


def test_a_float_run_has_no_hardware_form(tmp_path, fake_ssd_run):
    from pfjetlite.ssd.config import load_ssd_config
    from pfjetlite.ssd.deploy import final_model
    from pfjetlite.ssd.train import build_ssd

    cfg = load_ssd_config(None, ["model.widths=[8,8,8,8,8,8,8,8,8,8,8]"])
    run = fake_ssd_run(tmp_path / "f", cfg, build_ssd(cfg))
    with pytest.raises(ValueError, match="float run"):
        final_model(run / "checkpoints" / "best.pt")


def test_the_script_writes_the_package_of_an_exported_run(tmp_path, fake_ssd_run):
    from pfjetlite.ssd.export import export_ssd_run

    model, cfg = trained()
    run = save_run(fake_ssd_run, tmp_path, model, cfg)
    exported = export_ssd_run(run, tmp_path / "results" / "r", commit="abc1234")
    out = tmp_path / "pkg"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compress_for_fpga.py"), str(exported), "--out", str(out),
                        "--synthetic", "--events", "3"], cwd=ROOT, capture_output=True, text=True, check=False,
                       env=dict(os.environ, KERAS_BACKEND="torch"))
    assert r.returncode == 0, r.stderr[-3000:]
    ref = np.load(out / "reference.npz")
    assert ref["x"].shape[0] == 3 and ref["cls"].shape[0] == 3
    assert json.loads((out / "layers.json").read_text(encoding="utf-8"))["notes"]["final_compression"] == "applied"


def test_the_weights_in_the_package_are_on_their_grid(tmp_path, fake_ssd_run):
    """Power-of-two scale: every deployed weight is an integer times 2^-f of its channel, so the converter can take
    the integers as they are. Without final compression the stored weights would be the float ones."""
    from pfjetlite.ssd.deploy import final_model, write_package

    model, cfg = trained(["compress.scale=pow2"])
    run = save_run(fake_ssd_run, tmp_path, model, cfg)
    final, fcfg, notes = final_model(run / "checkpoints" / "best.pt")
    write_package(final, fcfg, notes, inputs(1), tmp_path / "pkg")
    w = np.load(tmp_path / "pkg" / "weights.npz")
    checked = 0
    for key in (k for k in w.files if k.endswith(".weight_kif")):
        weight = w[key.replace("_kif", "")]
        f = np.broadcast_to(w[key][2].reshape(w[key][2].shape + (1,) * (weight.ndim - w[key][2].ndim)), weight.shape)
        codes = weight * np.exp2(f)
        np.testing.assert_allclose(codes, np.round(codes), atol=1e-4, err_msg=key)
        checked += 1
    assert checked >= 10
