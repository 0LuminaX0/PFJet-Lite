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


def test_only_4_and_8_bit_networks_on_power_of_two_steps_pass_the_width_check(tmp_path, fake_ssd_run):
    """The FPGA set takes 4- and 8-bit weights and data with power-of-two steps: W8A8 and W4A8 pass; 6-bit weights,
    10-bit early lanes and the float scale are refused, and a refused package writes nothing."""
    from pfjetlite.ssd.deploy import final_model, layer_table, width_problems, write_package

    def problems(overrides):
        model, cfg = trained(["compress.scale=pow2", "compress.input_bits=8", *overrides])
        run = save_run(fake_ssd_run, tmp_path, model, cfg, name="r" + str(abs(hash(tuple(overrides)))))
        final, fcfg, _ = final_model(run / "checkpoints" / "best.pt")
        return width_problems(fcfg, layer_table(final), (4, 8))

    assert problems([]) == []
    assert problems(["compress.weight_bits=4"]) == []
    assert any("weight_bits 6" in p for p in problems(["compress.weight_bits=6"]))
    assert any(p.startswith("lane ") for p in problems(["compress.early_data_bits=10"]))
    model, cfg = trained()  # BASE: the float scale
    run = save_run(fake_ssd_run, tmp_path, model, cfg, name="fscale")
    final, fcfg, notes = final_model(run / "checkpoints" / "best.pt")
    assert any("scale is float" in p for p in width_problems(fcfg, layer_table(final), (4, 8)))
    model, cfg = trained(["compress.input_bits=8", "compress.weight_bits=4"])  # W4A8 on the float scale
    run = save_run(fake_ssd_run, tmp_path, model, cfg, name="fscale-w4a8")
    f2, c2, _ = final_model(run / "checkpoints" / "best.pt")
    assert width_problems(c2, layer_table(f2), (4, 8), pow2=False) == []
    assert width_problems(c2, layer_table(f2), (4, 8))
    with pytest.raises(ValueError, match="power-of-two"):
        write_package(final, fcfg, notes, inputs(1), tmp_path / "refused", allowed_bits=(4, 8))
    assert not (tmp_path / "refused").exists()


def test_the_script_writes_one_package_per_run_and_an_index(tmp_path, fake_ssd_run):
    import csv

    from pfjetlite.ssd.export import export_ssd_run

    runs = []
    for name, bits in (("a", 8), ("b", 4)):
        model, cfg = trained(["compress.scale=pow2", "compress.input_bits=8", f"compress.weight_bits={bits}"])
        run = save_run(fake_ssd_run, tmp_path, model, cfg, name=name)
        runs.append(export_ssd_run(run, tmp_path / "results" / name, commit="abc1234"))
    out = tmp_path / "set"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "compress_for_fpga.py"), *map(str, runs), "--out", str(out),
                        "--synthetic", "--events", "2", "--bits", "4", "8"], cwd=ROOT, capture_output=True, text=True,
                       check=False, env=dict(os.environ, KERAS_BACKEND="torch"))
    assert r.returncode == 0, r.stderr[-3000:]
    for name in ("a", "b"):
        assert np.load(out / name / "reference.npz")["x"].shape[0] == 2
    rows = list(csv.DictReader(open(out / "models.csv", encoding="utf-8")))
    assert [(row["name"], row["weight_bits"]) for row in rows] == [("a", "8"), ("b", "4")]
    assert "`a/`" in (out / "README.md").read_text(encoding="utf-8")


def test_the_fpga_set_is_shipped_and_small():
    """Every model of FPGA_SET is a shipped exported run under 30,000 non-zero parameters with 4- and 8-bit weights
    and data and power-of-two steps, except the float-scale members it names."""
    import csv

    import yaml

    spec = importlib.util.spec_from_file_location("compress_for_fpga", ROOT / "scripts" / "compress_for_fpga.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    index = {r["run"]: r for r in csv.DictReader(open(ROOT / "checkpoints" / "index.csv", encoding="utf-8"))}
    assert 3 <= len(mod.FPGA_SET) <= 5 and mod.FLOAT_SCALE <= set(mod.FPGA_SET)
    for name, run in mod.FPGA_SET.items():
        folder = ROOT / run
        assert (folder / "model.pt").is_file(), run
        assert int(index[folder.name]["params_nonzero"]) < 30_000, run
        c = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))["compress"]
        bits = {c["weight_bits"], c["data_bits"], c["input_bits"],
                *(b for b in (c.get("group_weight_bits") or []) + (c.get("group_data_bits") or []) if b)}
        assert bits <= {4, 8} and not c.get("early_data_bits"), run
        assert (c.get("scale") in (None, "pow2")) != (name in mod.FLOAT_SCALE), run
