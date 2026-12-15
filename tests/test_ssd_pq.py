"""The PQuantML conversion of the jet SSD (pfjetlite.models.ssd_pq).

Needs KERAS_BACKEND=torch (scripts/run_tests.py sets it). Small inputs (64 x 72) keep it
fast: the network is fully convolutional, so the conversion does not depend on the image size."""
from __future__ import annotations

import copy
import json
import importlib.util
import os

import pytest
import torch
import torch.nn as nn

pytestmark = [
    pytest.mark.pquant,
    pytest.mark.skipif(os.environ.get("KERAS_BACKEND") != "torch", reason="run with KERAS_BACKEND=torch (scripts/run_tests.py)"),
    pytest.mark.skipif(importlib.util.find_spec("pquant") is None, reason="PQuantML not installed"),
]

from pfjetlite.models.ssd_torch import JetSSD, WIDTHS_P  # noqa: E402
from pfjetlite.ssd.config import SSDCompressCfg  # noqa: E402

SHAPE = (3, 64, 72)


def trained_like(act="prelu", l2norm=True, attention=True, seed=0) -> JetSSD:
    """Model P with BN statistics and affine parameters away from their initial values, as after training."""
    torch.manual_seed(seed)
    m = JetSSD(WIDTHS_P, act=act, l2norm=l2norm, attention=attention).eval()
    with torch.no_grad():
        for bn in (x for x in m.modules() if isinstance(x, nn.BatchNorm2d)):
            bn.running_mean.uniform_(-0.2, 0.2)
            bn.running_var.uniform_(0.5, 2.0)
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.1, 0.1)
        for p in (x for x in m.modules() if isinstance(x, nn.PReLU)):
            p.weight.uniform_(0.05, 0.4)
    return m


def compress(m, quant=True, norm="event_std", **kw):
    from pfjetlite.models.ssd_pq import compress_ssd

    return compress_ssd(copy.deepcopy(m), SSDCompressCfg(enabled=True, **kw), norm, enable_quantization=quant,
                        input_shape=SHAPE).eval()


def calibrated(m, n=3, seed=1, **kw):
    from pfjetlite.models.ssd_pq import calibrate

    q = compress(m, **kw)
    g = torch.Generator().manual_seed(seed)
    calibrate(q, [torch.randn(2, *SHAPE, generator=g) for _ in range(n)], torch.device("cpu"))
    return q


VARIANTS = [("prelu", True, True), ("relu", True, True), ("relu", False, False), ("prelu", False, True),
            ("relu", False, True)]


@pytest.mark.parametrize("act,l2norm,attention", VARIANTS)
def test_without_quantization_the_compressed_model_is_the_float_model(act, l2norm, attention):
    m = trained_like(act, l2norm, attention)
    x = torch.randn(2, *SHAPE)
    with torch.no_grad():
        ref, out = m(x, with_aux=False), compress(m, quant=False)(x, with_aux=False)
    for a, b in zip(ref, out):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), float((a - b).abs().max())


@pytest.mark.parametrize("act,l2norm,attention", VARIANTS)
def test_check_quantization_finds_nothing_on_the_inference_path(act, l2norm, attention):
    from pfjetlite.models.ssd_pq import check_inference_quantization

    q = calibrated(trained_like(act, l2norm, attention))
    assert check_inference_quantization(q) is True


def test_layers_are_folded_and_the_training_branch_stays_float():
    from pquant.core.torch.layers import PQConv2dBatchNorm

    q = compress(trained_like())
    inference = [x for k in ("backbone", "neck1", "head1") for x in getattr(q, k).modules()]
    assert not any(isinstance(x, nn.BatchNorm2d) for x in inference)  # every BN is folded
    assert sum(isinstance(x, PQConv2dBatchNorm) for x in inference) == 17  # stem + 8 blocks x 2
    aux = list(q.aux.modules())
    assert any(type(x) is nn.Conv2d for x in aux) and any(type(x) is nn.BatchNorm2d for x in aux)  # stays float


def test_prelu_outputs_reach_a_signed_lane_and_relu_outputs_an_unsigned_one():
    """Under the preset, PReLU's negative outputs were clipped by the next unsigned lane."""
    for act, k in (("prelu", 1), ("relu", 0)):
        q = calibrated(trained_like(act))
        dw = q.backbone[2][0]  # the first depthwise fold: reads the stem's activation (through the pool)
        assert int(dw.input_quantizer.k) == k
        assert int(q.backbone[1].input_quantizer.k) == k
    q = calibrated(trained_like("prelu"))
    x = -torch.rand(1, 29, 8, 8) * 0.5
    lane_in = q.backbone[2][0].input_quantizer
    assert (lane_in(q.backbone[0][2](x)) < 0).any()  # negative PReLU outputs survive the next lane


def test_lane_widths_follow_the_config():
    q = calibrated(trained_like("relu"), data_bits=8, input_bits=16, head_bits=12, weight_bits=6)
    stem = q.backbone[0][0]

    def width(quantizer):
        k, i, f = quantizer.get_quantization_bits()
        return int(round(float((k + i + f).max())))

    assert width(stem.input_quantizer) == 16 and int(stem.input_quantizer.k) == 1  # event_std input is signed
    relu = q.backbone[0][2]
    assert width(relu.input_quantizer) == 8 and int(relu.input_quantizer.k) == 0  # 8 bits, not 9
    assert width(q.backbone[2][2].weight_quantizer) == 6
    cls = q.head1.cls
    assert cls.quantize_output and width(cls.output_quantizer) == 12 and int(cls.output_quantizer.k) == 1
    q2 = calibrated(trained_like("relu"), norm="log1p", input_bits=8)
    assert width(q2.backbone[0][0].input_quantizer) == 8 and int(q2.backbone[0][0].input_quantizer.k) == 0


def test_edge_bits_set_the_stem_and_heads_only():
    q = calibrated(trained_like("relu"), weight_bits=4, data_bits=4, edge_weight_bits=8, edge_data_bits=8)

    def wbits(layer):
        k, i, f = layer.weight_quantizer.get_quantization_bits()
        return int(round(float((k + i + f).max())))

    assert wbits(q.backbone[0][0]) == 8 and wbits(q.head1.cls) == 8
    assert wbits(q.backbone[2][0]) == 4 and wbits(q.backbone[3][2]) == 4
    k, i, f = q.head1.loc.input_quantizer.get_quantization_bits()
    assert int(round(float(k + i + f))) == 8


# ---- mixed precision per group: stem, blocks 1-8, heads --------------------------------------------------------------
GW = [7, 6, 6, 6, 6, 5, 5, 5, 5, 3]  # all different from the 8-bit defaults, so a lane that ignores its group shows
GD = [None, 6, 6, 7, 5, 5, 5, 4, 4, 3]
BLOCKS = (0, 2, 3, 4, 6, 7, 8, 10, 11)  # backbone index of each group's Sequential (stem, blocks 1-8)


def _width(quantizer) -> int:
    k, i, f = quantizer.get_quantization_bits()
    return round(float((k + i + f).max()))


def _quantizer_bits(q) -> dict:
    from pfjetlite.models.ssd_pq import inference_view

    return {n: [float(t.float().mean()) for t in m.get_quantization_bits()]
            for n, m in inference_view(q).named_modules() if type(m).__name__ == "Quantizer"}


def test_group_bits_set_each_group_its_weights_and_the_lanes_it_reads():
    from pquant.core.torch.layers import PQConv2dBatchNorm

    q = compress(trained_like("relu", l2norm=False), norm="log1p", input_bits=8, group_weight_bits=GW,
                 group_data_bits=GD)
    for g, idx in enumerate(BLOCKS):
        block = list(q.backbone[idx])
        folds = [m for m in block if isinstance(m, PQConv2dBatchNorm)]
        acts = [m for m in block if not isinstance(m, PQConv2dBatchNorm) and hasattr(m, "input_quantizer")]
        assert [_width(f.weight_quantizer) for f in folds] == [GW[g]] * len(folds), g
        if g == 0:
            assert _width(folds[0].input_quantizer) == 8  # the stem reads the input lane (input_bits)
        else:
            assert [_width(f.input_quantizer) for f in folds] == [GD[g], GD[g]], g  # both folds read group g's lanes
            assert _width(acts[0].input_quantizer) == GD[g], g  # the lane between the depthwise and pointwise fold
        reader = GD[g + 1] if g < 8 else 8  # the block's output lane is as wide as its reader's; the neck: data_bits
        assert _width(acts[-1].input_quantizer) == reader, g
    for pool, g in ((1, 1), (5, 4), (9, 7)):  # a pool's lane is its reader's
        assert _width(q.backbone[pool].input_quantizer) == GD[g]
    for name in ("loc", "cls", "reg"):
        head = getattr(q.head1, name)
        assert _width(head.weight_quantizer) == 3 and _width(head.input_quantizer) == 3
        assert _width(head.output_quantizer) == 8  # head_bits
    eca = q.neck1[0]
    assert _width(eca.q_in) == 8  # the neck keeps data_bits


def test_group_lists_of_nulls_change_nothing():
    m = trained_like("relu", l2norm=False)
    plain = compress(m, norm="log1p", weight_bits=4, data_bits=6)
    nulls = compress(m, norm="log1p", weight_bits=4, data_bits=6, group_weight_bits=[None] * 10,
                     group_data_bits=[None] * 10)
    assert _quantizer_bits(nulls) == _quantizer_bits(plain)


def test_cost_counts_every_group_at_its_own_bits():
    from pfjetlite.ssd.cost import cost_report

    m = trained_like("relu", l2norm=False)
    r = cost_report(compress(m, norm="log1p", input_bits=8, group_weight_bits=GW, group_data_bits=GD),
                    input_shape=SHAPE)
    rows = {row["layer"]: row for row in r["layers"]}
    for g, idx in enumerate(BLOCKS):
        convs = [row for name, row in rows.items() if name.startswith(f"backbone.{idx}.")]
        assert convs and all(row["weight_bits"] == GW[g] for row in convs), g
        assert all(row["input_bits"] == (8 if g == 0 else GD[g]) for row in convs), g
    for name in ("loc", "cls", "reg"):
        assert rows[f"head1.{name}"]["weight_bits"] == 3 and rows[f"head1.{name}"]["input_bits"] == 3
    for row in r["layers"]:
        assert row["bops"] == pytest.approx(row["weight_memory_bits"] * row["input_bits"] * row["positions"], rel=1e-6)
        assert row["weight_memory_bits"] == pytest.approx(row["weights_nonzero"] * row["weight_bits"], rel=1e-6)
    t = r["total"]
    assert t["weight_memory_bits"] == pytest.approx(sum(row["weight_memory_bits"] for row in r["layers"]))
    eight = cost_report(compress(m, norm="log1p", input_bits=8), input_shape=SHAPE)["total"]
    assert t["weight_memory_bits"] < eight["weight_memory_bits"] and t["bops"] < eight["bops"]


@pytest.mark.parametrize("kw,match_", [
    ({"group_weight_bits": [8] * 9}, "10 entries"),
    ({"group_data_bits": [None] + [8] * 8}, "10 entries"),
    ({"group_weight_bits": [8] * 9 + [1]}, "between 2 and 32"),
    ({"group_weight_bits": [8] * 9 + [True]}, "between 2 and 32"),
    ({"group_data_bits": [8] * 10}, "stem.*null"),
    ({"group_weight_bits": [8] * 10, "edge_weight_bits": 8}, "set one"),
    ({"group_data_bits": [None] + [8] * 9, "edge_data_bits": 8}, "set one"),
])
def test_group_bits_are_validated(kw, match_):
    from pfjetlite.models.ssd_pq import compress_ssd
    from pfjetlite.ssd.config import check_group_bits

    with pytest.raises(ValueError, match=match_):
        check_group_bits(SSDCompressCfg(enabled=True, **kw))
    with pytest.raises(ValueError, match=match_):  # also when a model is converted without the config loader
        compress_ssd(trained_like(), SSDCompressCfg(enabled=True, **kw), "event_std", input_shape=SHAPE)


def test_group_bits_load_from_yaml_with_nulls():
    from pfjetlite.ssd.config import load_ssd_config

    c = load_ssd_config(None, ["run.amp=fp32", "compress.enabled=true",
                               "compress.group_weight_bits=[8, 8, 8, 8, 8, 4, 4, 4, 4, 4]",
                               "compress.group_data_bits=[null, 8, 8, 8, 4, 4, 4, 4, 4, 8]"])
    assert c.compress.group_weight_bits == [8, 8, 8, 8, 8, 4, 4, 4, 4, 4]
    assert c.compress.group_data_bits == [None, 8, 8, 8, 4, 4, 4, 4, 4, 8]
    with pytest.raises(ValueError, match="stem"):
        load_ssd_config(None, ["run.amp=fp32", "compress.enabled=true", f"compress.group_data_bits={[8] * 10}"])


def test_every_lane_is_built_and_calibrated():
    """The lanes of PQ layers are created at their first forward pass, in the layer's mode; built after calibration
    started, they kept integer bits 0 and clipped at 1 (16-bit outputs were 90% off)."""
    from pfjetlite.models.ssd_pq import quantizers

    m = trained_like()
    q = calibrated(m)
    x = torch.randn(2, *SHAPE)
    with torch.no_grad():
        stem_out = m.backbone[0][1](m.backbone[0][0](x))  # BN output before the activation: |x| > 1
    lane = q.head1.loc.input_quantizer
    assert float(lane.get_quantization_bits()[1]) > 0  # the head reads values above 1 (L2Norm scale 20)
    assert float(q.backbone[0][0].input_quantizer.get_quantization_bits()[1]) > 0  # a normal input exceeds 1
    assert float(stem_out.abs().max()) > 1
    assert all(hasattr(layer, "input_quantizer") for layer in q.modules() if hasattr(layer, "quantize_input")
               and getattr(layer, "quantize_input") and type(layer).__name__.startswith("PQ")), "unbuilt layer"
    assert len(quantizers(q)) > 60


def test_sixteen_bits_everywhere_is_close_to_float():
    m = trained_like()
    x = torch.randn(2, *SHAPE)
    q = calibrated(m, weight_bits=16, data_bits=16, head_bits=16, inner_bits=24)
    with torch.no_grad():
        for a, b in zip(m(x, with_aux=False), q(x, with_aux=False)):
            assert float((a - b).abs().mean() / b.abs().mean()) < 2e-3


def test_final_compression_does_not_change_the_eval_outputs():
    from pquant.core.torch.layers import apply_final_compression

    q = calibrated(trained_like())
    x = torch.randn(2, *SHAPE)
    with torch.no_grad():
        before = q(x, with_aux=False)
        apply_final_compression(q)
        after = q(x, with_aux=False)
    for a, b in zip(before, after):
        assert torch.allclose(a, b, atol=1e-6), float((a - b).abs().max())


def test_training_mode_runs_and_reaches_every_weight():
    q = calibrated(trained_like())
    q.train()
    loc, cls, reg = q(torch.randn(2, *SHAPE))
    (loc.square().mean() + cls.square().mean() + reg.square().mean()).backward()
    # a plain PQConv keeps the wrapped nn.Conv's own `weight` next to `_weight`: stale, never used
    stale = {f"{n}.weight" for n, m in q.named_modules() if "weight" in m._parameters and "_weight" in m._parameters}
    assert stale == {"neck1.1.conv.weight", "head1.loc.weight", "head1.cls.weight", "head1.reg.weight"}
    missing = [n for n, p in q.named_parameters() if p.requires_grad and p.grad is None
               and not n.startswith("aux") and "quantizer" not in n and n not in stale]
    assert not missing, missing


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_compression_on_the_gpu_keeps_every_lane_on_the_gpu():
    from pfjetlite.models.ssd_pq import compress_ssd, quantizers

    q = compress_ssd(trained_like().cuda(), SSDCompressCfg(enabled=True), "event_std", input_shape=SHAPE)
    assert all(p.device.type == "cuda" for qz in quantizers(q) for p in qz.parameters())
    q.train()
    loc, cls, reg = q(torch.randn(2, *SHAPE, device="cuda").contiguous(memory_format=torch.channels_last))
    (loc.sum() + cls.sum() + reg.sum()).backward()


def test_a_model_cannot_be_compressed_twice():
    from pfjetlite.models.ssd_pq import compress_ssd

    q = compress(trained_like())
    with pytest.raises(ValueError):
        compress_ssd(q, SSDCompressCfg(enabled=True), "event_std", input_shape=SHAPE)


def test_cost_of_the_float_model_is_its_macs_at_32_bits():
    from pfjetlite.ssd.cost import cost_report

    r = cost_report(trained_like(), input_shape=SHAPE)["total"]
    assert r["ebops"] is None
    assert r["bops"] == pytest.approx(r["macs"] * 32 * 32)
    assert r["params"] == 106_099 + 1 * 3  # conv weights of P + the ECA kernel (k = 3)


def test_cost_of_the_compressed_model():
    from pfjetlite.ssd.cost import cost_report

    m = trained_like()
    f = cost_report(m, input_shape=SHAPE)
    q = cost_report(calibrated(m), input_shape=SHAPE)
    t = q["total"]
    assert t["macs"] <= f["total"]["macs"]  # weights rounded to 0 drop out
    assert t["params"] > f["total"]["params"]  # the folds add a bias per output channel
    stem = q["layers"][0]
    assert stem["input_bits"] == 16 and stem["weight_bits"] == 8
    dw = next(r for r in q["layers"] if r["groups"] > 1)
    # one 8-bit input channel per weight (as counted with the patch); plus the folded bias, which PQuantML counts as 16
    # bits per *input element*: channels x positions for this stride-1 depthwise layer
    channels = dw["weights"] // 9
    assert dw["ebops"] == pytest.approx(dw["weights"] * 8 * 8 + 16 * channels * dw["positions"])
    pw = next(r for r in q["layers"] if r["groups"] == 1 and r["layer"] != "backbone.0.0")
    assert pw["bops"] == pytest.approx(pw["macs"] * 8 * 8, rel=1e-6)
    assert t["ebops"] > t["ebops_conv"] > 0  # pools and the gate add their own EBOPs


# ---- the QAT loop (pfjetlite.ssd.train with compress.enabled) ---------------------------------------------------------
def _ov(processed_dir, epochs=1, **extra):
    ov = ["data.train_limit=12", "data.val_limit=8", "data.workers=0", "data.warm_cache=false", "data.repeat=1",
          f"optim.epochs={epochs}", "optim.batch_size=4", "optim.milestones=[1]", "run.device=cpu", "run.amp=fp32",
          "run.channels_last=false", "run.log_every=0", f"data.root={processed_dir.as_posix()}",
          "model.widths=[8,8,8,8,8,8,8,8,8,8,8]"]
    return ov + [f"{k.replace('__', '.')}={v}" for k, v in extra.items()]


@pytest.fixture(scope="module")
def float_init(processed_dir, tmp_path_factory):
    from pfjetlite.ssd.config import load_ssd_config
    from pfjetlite.ssd.train import fit_ssd

    d = tmp_path_factory.mktemp("float") / "ssd-float"
    fit_ssd(load_ssd_config(None, _ov(processed_dir)), d, log=lambda s: None)
    return d / "checkpoints" / "best.pt"


def _qat_cfg(processed_dir, init, **extra):
    from pfjetlite.ssd.config import load_ssd_config

    kw = dict(compress__enabled="true", compress__init=init.as_posix(), compress__pretraining_epochs=1,
              compress__fine_tuning_epochs=1, compress__calibration_batches=2)
    kw.update(extra)
    return load_ssd_config(None, _ov(processed_dir, **kw))


@pytest.mark.data
@pytest.mark.slow
def test_qat_runs_the_three_stages_resumes_identically_and_finalises(processed_dir, float_init, tmp_path):
    from pfjetlite.ssd.train import fit_ssd, load_ssd_checkpoint

    cfg = _qat_cfg(processed_dir, float_init)
    full = fit_ssd(cfg, tmp_path / "full", log=lambda s: None)
    assert full["complete"] and full["epochs"] == 3
    hist = [json.loads(x) for x in (tmp_path / "full" / "metrics.jsonl").read_text().splitlines()]
    assert [h["stage"] for h in hist] == ["pretraining", "main", "fine_tuning"]
    assert all(h["cost"]["ebops"] > 0 and h["cost"]["bops"] > 0 and h["lanes"] for h in hist)
    fc = full["final_compression"]
    assert fc["val_map_std_after"] == pytest.approx(fc["val_map_std_before"], abs=1e-9)  # stored = trained function
    final = torch.load(tmp_path / "full" / "checkpoints" / "final.pt", weights_only=False)
    assert any(k.endswith("final_compression_done") and bool(v) for k, v in final["model"].items())

    fit_ssd(cfg, tmp_path / "half", log=lambda s: None, max_epochs_this_job=2)  # stops inside the main stage
    fit_ssd(cfg, tmp_path / "half", resume=True, log=lambda s: None)
    a = torch.load(tmp_path / "full" / "checkpoints" / "last.pt", weights_only=False)
    b = torch.load(tmp_path / "half" / "checkpoints" / "last.pt", weights_only=False)
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert a["pq_stage"] == b["pq_stage"]

    model, cfg2 = load_ssd_checkpoint(tmp_path / "full" / "checkpoints" / "final.pt", torch.device("cpu"))
    assert cfg2.compress.enabled and getattr(model, "pq_config", None) is not None


@pytest.mark.data
@pytest.mark.slow
def test_qat_refuses_an_init_of_another_network(processed_dir, float_init, tmp_path):
    from pfjetlite.ssd.train import fit_ssd

    cfg = _qat_cfg(processed_dir, float_init, model__act="relu")
    with pytest.raises(ValueError, match="does not match"):
        fit_ssd(cfg, tmp_path / "r", log=lambda s: None)


def test_compress_needs_fp32():
    from pfjetlite.ssd.config import load_ssd_config

    with pytest.raises(ValueError, match="fp32"):
        load_ssd_config(None, ["compress.enabled=true", "run.amp=bf16"])


def test_percentile_calibration_fixes_the_ranges_below_the_outliers():
    from pfjetlite.models.ssd_pq import calibrate_percentile

    m = trained_like()
    q = calibrated(m)
    x = torch.randn(2, *SHAPE)
    x[0, 0, 5, 5] = 1000.0  # one outlier cell, as in a sparse event: the maximum would need 11 integer bits
    lanes = calibrate_percentile(q, [x], torch.device("cpu"), quantile=0.999)
    stem = q.backbone[0][0].input_quantizer
    assert lanes["backbone.0.0.input_quantizer"] <= 3  # |N(0,1)| at 99.9%: ~3.3 -> 2 integer bits (+ sign)
    assert stem.dynamic_data_mode == "never"
    k, i, f = stem.get_quantization_bits()
    assert float(k + i + f) == 16
    q.train()  # a fixed lane stays fixed in training
    with torch.no_grad():
        q(x, with_aux=False)
    assert float(stem.get_quantization_bits()[1]) == lanes["backbone.0.0.input_quantizer"]


def test_calibration_sets_fixed_lanes_from_the_data_and_training_keeps_them():
    """compress.dynamic never: calibration gives every data lane the integer bits of the largest |x|
    it sees (quantile 1.0) and training leaves them. Before, calibrate() moved only the tracker, so fixed lanes kept
    their built defaults: the stem's input lane here would not hold the inputs."""
    from pfjetlite.models.ssd_pq import calibrate, lane_bits

    q = compress(trained_like(), dynamic="never")
    x = torch.randn(2, *SHAPE) * 30
    calibrate(q, [x], torch.device("cpu"))
    lanes = lane_bits(q)
    need = float(torch.ceil(torch.log2(x.abs().max())))
    assert lanes["backbone.0.0.input_quantizer"][1] == need
    q.train()  # a batch ten times larger saturates; the lanes do not move
    with torch.no_grad():
        q(x * 10, with_aux=False)
    assert lane_bits(q) == lanes


def test_float_scale_reaches_every_lane_and_calibration():
    """compress.scale float: every lane of the model drops the power-of-two range, including the
    lanes PQuantML builds at the first forward pass, and calibration fixes a data lane so that the largest |x| it saw
    lands on the top code instead of rounding its range up to 2**ceil(log2 max)."""
    from pfjetlite.models.ssd_pq import calibrate, lane_bits, quantizers

    assert all(q.pow2_scale for q in quantizers(compress(trained_like(), dynamic="never")))
    q = compress(trained_like(), dynamic="never", scale="float")
    lanes = quantizers(q)
    assert lanes and not any(m.pow2_scale for m in lanes)
    x = torch.randn(2, *SHAPE) * 30
    calibrate(q, [x], torch.device("cpu"))
    k, i, f = lane_bits(q)["backbone.0.0.input_quantizer"]
    top = 2.0 ** i - 2.0 ** (-f)
    assert i != round(i)
    assert abs(top - float(x.abs().max())) < 1e-3 * float(x.abs().max())
    with pytest.raises(ValueError):
        from pfjetlite.ssd.config import SSDConfig, validate
        validate(SSDConfig(compress=SSDCompressCfg(enabled=True, scale="log")))


def test_calibrated_fixed_lanes_hold_the_data_they_were_calibrated_on():
    """Every lane, not only the first: the calibration pass measures each lane on unquantized inputs. Before, it ran
    with every lane at its built range (0 integer bits), so each downstream lane saw its upstream lanes saturated and
    was set far too narrow (a lane reading up to 50 fixed at 16); the smoke run scored 0.003 against the tracker's 0.73."""
    from pfjetlite.models.ssd_pq import _Inference, calibrate

    q = compress(trained_like("relu", False, True), norm="log1p", dynamic="never", input_bits=8)
    x = torch.rand(2, *SHAPE) * 5
    calibrate(q, [x], torch.device("cpu"))
    lanes = {n: m for n, m in _Inference(q).named_modules() if type(m).__name__ == "Quantizer" and m.is_data}
    seen = {}
    hooks = [m.register_forward_hook(lambda mod, a, o, n=n: seen.__setitem__(n, float(a[0].abs().max())))
             for n, m in lanes.items()]
    with torch.no_grad():
        q(x, with_aux=False)
    for h in hooks:
        h.remove()
    over = {n: (v, 2 ** float(lanes[n].get_quantization_bits()[1])) for n, v in seen.items()
            if v > 1.1 * 2 ** float(lanes[n].get_quantization_bits()[1])}
    assert len(seen) > 20 and not over, over


def test_calibration_quantile_below_one_clips_the_outliers():
    from pfjetlite.models.ssd_pq import calibrate, lane_bits

    q = compress(trained_like(), dynamic="never", calibration_quantile=0.999)
    x = torch.randn(2, *SHAPE)
    x[0, 0, 5, 5] = 1000.0
    calibrate(q, [x], torch.device("cpu"), quantile=0.999)
    assert lane_bits(q)["backbone.0.0.input_quantizer"][1] <= 2


def test_fixed_lanes_need_calibration_and_a_valid_quantile():
    from pfjetlite.ssd.config import load_ssd_config

    with pytest.raises(ValueError, match="calibration_batches"):
        load_ssd_config(None, ["compress.enabled=true", "run.amp=fp32", "compress.dynamic=never"])
    with pytest.raises(ValueError, match="calibration_quantile"):
        load_ssd_config(None, ["compress.enabled=true", "run.amp=fp32", "compress.calibration_quantile=1.5"])
    load_ssd_config(None, ["compress.enabled=true", "run.amp=fp32", "compress.dynamic=never",
                           "compress.calibration_batches=4"])


@pytest.mark.data
@pytest.mark.slow
def test_qat_with_fixed_lanes_keeps_the_calibrated_lanes_every_epoch(processed_dir, float_init, tmp_path):
    from pfjetlite.ssd.train import fit_ssd, load_ssd_checkpoint
    from pfjetlite.models.ssd_pq import lane_bits

    cfg = _qat_cfg(processed_dir, float_init, compress__dynamic="never", compress__pretraining_epochs=0,
                   compress__fine_tuning_epochs=0, optim__epochs=2)
    lines = []
    fit_ssd(cfg, tmp_path / "r", log=lines.append)
    assert any("fixed at the 1 quantile" in s for s in lines)
    hist = [json.loads(x) for x in (tmp_path / "r" / "metrics.jsonl").read_text().splitlines()]
    assert len(hist) == 2 and hist[0]["lanes"] == hist[1]["lanes"]
    model, _ = load_ssd_checkpoint(tmp_path / "r" / "checkpoints" / "last.pt", torch.device("cpu"))
    assert lane_bits(model) == hist[1]["lanes"]  # the fixed ranges are in the checkpoint


# ---- structured pruning, distillation and frozen BN statistics -------------------------------------------------------
def _folds(q):
    from pfjetlite.models.ssd_pq import fold_class

    return {n: m for n, m in q.named_modules() if isinstance(m, fold_class())}


@pytest.mark.parametrize("prune,stem_pruned,attention", [("pointwise", False, True), ("pointwise_stem", True, True),
                                                          ("pointwise", False, False)])
def test_pdp_prunes_the_pointwise_folds_only(prune, stem_pruned, attention):
    q = compress(trained_like(attention=attention), pruning="pdp", sparsity=0.5, pretraining_epochs=1, prune=prune)
    folds = _folds(q)
    pruned = {n for n, m in folds.items() if m.enable_pruning}
    # the last backbone fold feeds the neck (ECA mixes neighbouring channels), the heads and the training branch
    last = [n for n, m in folds.items() if n.startswith("backbone.")][-1]
    assert folds[last].groups == 1
    expected = {n for n, m in folds.items() if m.groups == 1 and n not in ("backbone.0.0", last)}
    assert pruned == expected | ({"backbone.0.0"} if stem_pruned else set())
    assert all(m.groups > 1 for n, m in folds.items() if n not in pruned and n not in ("backbone.0.0", last))
    others = [m for n, m in q.named_modules() if hasattr(m, "enable_pruning") and n not in folds]
    assert others and not any(m.enable_pruning for m in others)  # heads and ECA's conv are never pruned


def test_without_pruning_no_layer_prunes():
    q = compress(trained_like())
    assert not any(getattr(m, "enable_pruning", False) for m in q.modules())


def _mask_channels(q, name, channels):
    """Prune `channels` of fold `name` by hand: PDP's stored mask, as in pretraining and fine-tuning."""
    m = _folds(q)[name]
    with torch.no_grad():
        m.pruning_layer.mask[channels] = 0.0
    return m


@pytest.mark.parametrize("mode", ["eval", "train", "final"])
def test_a_pruned_channel_outputs_exactly_zero(mode):
    from pquant.core.torch.layers import apply_final_compression

    g = torch.Generator().manual_seed(1)
    q = compress(trained_like(), pruning="pdp", sparsity=0.5, pretraining_epochs=1)
    from pfjetlite.models.ssd_pq import calibrate

    calibrate(q, [torch.randn(2, *SHAPE, generator=g) for _ in range(2)], torch.device("cpu"))
    name = next(n for n, m in _folds(q).items() if m.enable_pruning)  # the first pruned (pointwise) fold
    fold = _mask_channels(q, name, [0, 3])
    out = {}
    h = fold.register_forward_hook(lambda mod, inp, o: out.__setitem__("y", o.detach()))
    x = torch.randn(2, *SHAPE, generator=g)
    if mode == "final":
        apply_final_compression(q)
        assert float(fold._bias.detach()[[0, 3]].abs().max()) == 0
    q.train(mode == "train")
    q(x, with_aux=False)
    h.remove()
    y = out["y"]
    assert float(y[:, [0, 3]].abs().max()) == 0.0
    assert float(y[:, 1].abs().max()) > 0  # the others still work


@pytest.mark.parametrize("mode", ["eval", "train", "final"])
def test_the_depthwise_channel_after_a_pruned_channel_outputs_exactly_zero(mode):
    """Its input is 0, but its folded bias would still emit a constant: the channel could not be removed."""
    from pquant.core.torch.layers import apply_final_compression

    g = torch.Generator().manual_seed(2)
    q = calibrated(trained_like(), pruning="pdp", sparsity=0.5, pretraining_epochs=1)
    folds = _folds(q)
    name = next(n for n, m in folds.items() if m.enable_pruning)  # backbone.2.2, the pointwise fold of block 1
    _mask_channels(q, name, [0, 3])
    block = int(name.split(".")[1])
    follower = folds[f"backbone.{block + 1}.0"]
    assert follower.groups > 1
    out = {}
    h = follower.register_forward_hook(lambda mod, inp, o: out.__setitem__("y", o.detach()))
    if mode == "final":
        apply_final_compression(q)
    q.train(mode == "train")
    q(torch.randn(2, *SHAPE, generator=g), with_aux=False)
    h.remove()
    assert float(out["y"][:, [0, 3]].abs().max()) == 0.0
    assert float(out["y"][:, 1].abs().max()) > 0


@pytest.mark.parametrize("act,prune", [("relu", "pointwise"), ("prelu", "pointwise_stem")])
def test_removing_the_dead_channels_keeps_the_outputs_and_shrinks_the_model(act, prune):
    from pfjetlite.models.ssd_pq import compress_ssd
    from pfjetlite.models.ssd_torch import inference_parameters
    from pfjetlite.ssd.channels import remove_dead_channels

    q = calibrated(trained_like(act=act), pruning="pdp", sparsity=0.5, pretraining_epochs=1, prune=prune)
    pruned = [n for n, m in _folds(q).items() if m.enable_pruning]
    for j, n in enumerate(pruned):
        _mask_channels(q, n, [j % 5, 7, 11 + j])
    x = torch.randn(2, *SHAPE, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ref = q.eval()(x, with_aux=False)

    def build(widths):
        ccfg = SSDCompressCfg(enabled=True, prune=prune)
        return compress_ssd(JetSSD(widths, act=act), ccfg, "event_std", input_shape=SHAPE)

    small, report = remove_dead_channels(q, build)
    assert len(report["removed"]) == len(pruned) and all(v == 3 for v in report["removed"].values())
    stem = 1 if prune == "pointwise_stem" else 0
    assert list(small.widths) == [w - 3 if 1 - stem <= i <= 7 else w for i, w in enumerate(WIDTHS_P)]
    assert inference_parameters(small) < inference_parameters(q)
    assert not any(getattr(m, "enable_pruning", False) for m in small.modules())
    with torch.no_grad():
        out = small.eval()(x, with_aux=False)
    for a, b in zip(ref, out):
        assert torch.equal(a, b), float((a - b).abs().max())
    assert q(x, with_aux=False)[0].shape == ref[0].shape  # the source model is left as it was


def test_pruning_keeps_check_quantization_clean():
    from pfjetlite.models.ssd_pq import check_inference_quantization

    q = compress(trained_like(), pruning="pdp", sparsity=0.5, pretraining_epochs=1)
    assert check_inference_quantization(q) is True


def test_pdp_config_and_bn_freeze_are_validated():
    from pfjetlite.ssd.config import load_ssd_config

    on = ["compress.enabled=true", "run.amp=fp32"]
    with pytest.raises(ValueError, match="sparsity"):
        load_ssd_config(None, on + ["compress.pruning=pdp", "compress.sparsity=0.5"])  # no pretraining
    with pytest.raises(ValueError, match="sparsity"):
        load_ssd_config(None, on + ["compress.pruning=pdp", "compress.pretraining_epochs=1"])  # no sparsity
    with pytest.raises(ValueError, match="pruning"):
        load_ssd_config(None, on + ["compress.pruning=wanda"])
    with pytest.raises(ValueError, match="compress.enabled"):
        load_ssd_config(None, ["compress.freeze_bn=true"])
    with pytest.raises(ValueError, match="distill"):
        load_ssd_config(None, ["distill.teacher=x.pt", "distill.temperature=0"])
    load_ssd_config(None, on + ["compress.pruning=pdp", "compress.sparsity=0.3", "compress.pretraining_epochs=5"])


def _distiller(**kw):
    from pfjetlite.ssd.distill import SSDDistiller

    return SSDDistiller(trained_like(seed=3), **kw)


def test_distillation_of_the_teacher_itself_is_zero_and_grid_two_is_ignored():
    d = _distiller()
    x = torch.randn(2, *SHAPE)
    t = d.teacher_outputs(x)
    junk = tuple(torch.randn(2, 7, a.shape[-1]) for a in t)  # grid-2 cells appended by the student in training
    s = tuple(torch.cat([a, b], 1) for a, b in zip(t, junk))
    r = d(x, s, torch.tensor(5))
    assert float(r["kd"]) == pytest.approx(0.0, abs=1e-6)


def test_distillation_trains_the_student_only_and_scales_with_the_weights():
    d = _distiller(weight=1.0, box_weight=0.0, temperature=2.0)
    student = trained_like(seed=4).train()
    x = torch.randn(2, *SHAPE)
    out = student(x)
    r = d(x, out, torch.tensor(4))
    assert float(r["kd"]) > 0 and float(r["kd_box"]) >= 0
    r["kd"].backward()
    assert all(p.grad is None for p in d.teacher.parameters())
    assert student.head1.cls.weight.grad is not None and float(student.head1.cls.weight.grad.abs().sum()) > 0
    d2 = _distiller(weight=2.0, box_weight=0.0)
    assert float(d2(x, tuple(o.detach() for o in out), torch.tensor(4))["kd"]) == pytest.approx(2 * float(r["kd"]), rel=1e-5)
    assert not d.teacher.training and not d.train().teacher.training  # the teacher stays in eval mode


def test_the_distilled_class_term_reads_only_the_cells_the_multibox_loss_scores():
    """On every cell, 83% of the term came from cells the teacher calls background with p > 0.99; pushing the 8-bit
    student to the float teacher's confidence there spread its logits until the head's output lane saturated, and the
    W8A8 model with either teacher diverged in 10 steps. The class term now reads the multibox loss's cells."""
    d = _distiller(weight=1.0, box_weight=0.0)
    x = torch.randn(2, *SHAPE)
    t = d.teacher_outputs(x)
    s = tuple(a.clone() for a in t)
    n_cells = t[1].shape[1]
    scored = torch.zeros(2, n_cells + 7, dtype=torch.bool)  # grid-2 cells appended, as the loss sees them
    scored[0, :5] = True
    s[1][1, 10, 1] += 3.0  # an unscored cell
    r = d(x, s, torch.tensor(5), scored=scored)
    assert float(r["kd"]) == pytest.approx(0.0, abs=1e-6)
    s[1][0, 2, 1] += 3.0  # a scored cell
    assert float(d(x, s, torch.tensor(5), scored=scored)["kd"]) > 1e-3
    assert float(d(x, s, torch.tensor(5))["kd"]) > float(d(x, s, torch.tensor(5), scored=scored)["kd"])  # all cells


def test_the_distilled_cells_are_a_validated_option():
    from pfjetlite.ssd.config import load_ssd_config

    assert load_ssd_config(None, ["distill.teacher=x.pt"]).distill.cells == "scored"
    with pytest.raises(ValueError, match="distill.cells"):
        load_ssd_config(None, ["distill.teacher=x.pt", "distill.cells=some"])


@pytest.mark.data
@pytest.mark.slow
def test_qat_with_pdp_and_a_teacher_runs_the_stages_and_prunes(processed_dir, float_init, tmp_path):
    from pfjetlite.ssd.train import fit_ssd

    cfg = _qat_cfg(processed_dir, float_init, compress__pruning="pdp", compress__sparsity=0.5,
                   distill__teacher=float_init.as_posix())
    full = fit_ssd(cfg, tmp_path / "pdp", log=lambda s: None)
    assert full["complete"]
    hist = [json.loads(x) for x in (tmp_path / "pdp" / "metrics.jsonl").read_text().splitlines()]
    assert [h["stage"] for h in hist] == ["pretraining", "main", "fine_tuning"]
    assert all(h["train_kd_cls"] >= 0 and "train_kd_box" in h for h in hist)
    assert hist[-1]["cost"]["params_nonzero"] < hist[0]["cost"]["params_nonzero"]  # channels were removed
    fc = full["final_compression"]
    assert fc["val_map_std_after"] == pytest.approx(fc["val_map_std_before"], abs=1e-9)
    # best.pt of a pruned run is a fine-tuning epoch (fixed masks): an unpruned pretraining epoch scores higher and
    # was picked before, so final.pt had nothing pruned
    assert hist[fc["epoch"]]["stage"] == "fine_tuning"
    ch = fc["channels"]  # the channel export: the network without the dead channels scores the same
    assert sum(ch["removed"].values()) > 0 and ch["cost"]["params"] < fc["cost"]["params"]
    assert ch["val_map_std"] == pytest.approx(fc["val_map_std_after"], abs=1e-9)
    from pfjetlite.ssd.train import load_ssd_checkpoint

    small, small_cfg = load_ssd_checkpoint(tmp_path / "pdp" / "checkpoints" / "final-small.pt", torch.device("cpu"))
    assert list(small.widths) == ch["widths"] and small_cfg.compress.pruning is None


@pytest.mark.data
@pytest.mark.slow
def test_a_teacher_with_another_input_scaling_is_refused(processed_dir, float_init, tmp_path):
    from pfjetlite.ssd.train import fit_ssd

    cfg = _qat_cfg(processed_dir, float_init, data__norm="log1p", compress__init="",
                   distill__teacher=float_init.as_posix())
    with pytest.raises(ValueError, match="another input"):
        fit_ssd(cfg, tmp_path / "t", log=lambda s: None)


def test_bn_recalibration_refuses_a_compressed_model():
    """The folds keep their own statistics and their lanes move in training mode: recalibrate the float init."""
    from pfjetlite.ssd.bn import recalibrate_bn

    with pytest.raises(ValueError, match="compressed"):
        recalibrate_bn(compress(trained_like()), [torch.randn(2, *SHAPE)], torch.device("cpu"))


@pytest.mark.data
@pytest.mark.slow
def test_the_float_init_is_recalibrated_before_conversion(processed_dir, float_init, tmp_path):
    """A float checkpoint's BN statistics are recomputed (DropBlock off) before the folds copy them."""
    from pfjetlite.ssd.train import build_model

    ck = torch.load(float_init, weights_only=False)
    stale = copy.deepcopy(ck)
    for k in stale["model"]:
        if k.endswith("running_var"):
            stale["model"][k] = stale["model"][k] * 3.0
    torch.save(stale, tmp_path / "stale.pt")
    cpu = torch.device("cpu")
    on = _folds(build_model(_qat_cfg(processed_dir, tmp_path / "stale.pt"), cpu, log=lambda s: None))
    off = _folds(build_model(_qat_cfg(processed_dir, tmp_path / "stale.pt", run__bn_recal_events=0), cpu,
                             log=lambda s: None))
    stem_float = ck["model"]["backbone.0.1.running_var"]  # recalibrated by the float run on the same events
    stem = next(iter(on))
    torch.testing.assert_close(on[stem].bn_out.running_var, stem_float, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(off[stem].bn_out.running_var, 3.0 * stem_float)


@pytest.mark.data
@pytest.mark.slow
def test_freeze_bn_trains_every_epoch_on_the_deployed_fold(processed_dir, float_init, tmp_path):
    from pfjetlite.ssd.train import fit_ssd, load_ssd_checkpoint

    cfg = _qat_cfg(processed_dir, float_init, compress__freeze_bn="true", compress__pretraining_epochs=0,
                   compress__fine_tuning_epochs=0, optim__epochs=1)
    fit_ssd(cfg, tmp_path / "f", log=lambda s: None)
    model, _ = load_ssd_checkpoint(tmp_path / "f" / "checkpoints" / "last.pt", torch.device("cpu"))
    assert all(bool(m.statistics_frozen) for m in _folds(model).values())


def test_ptq_map_skips_a_part_without_lanes_and_resumes(processed_dir, float_init, tmp_path, monkeypatch, capsys):
    """Jobs stopped at `acts8@0`: the stem's only data lane is the model input, so the part is empty. It is
    recorded as skipped, and a second call skips every variant already in the output (a stopped job resumes)."""
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "ptq_sensitivity.py"
    spec = importlib.util.spec_from_file_location("ptq_sensitivity", script)
    ptq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ptq)
    out = tmp_path / "ptq.json"
    argv = ["ptq_sensitivity.py", str(float_init.parent.parent), "--data-root", str(processed_dir), "--limit", "8",
            "--calib-batches", "1", "--workers", "0", "--device", "cpu", "--out", str(out),
            "--variants", "float", "acts8@0", "input20"]
    monkeypatch.setattr(sys, "argv", argv)
    ptq.main()
    first = json.loads(out.read_text())["variants"]
    assert set(first) == {"float", "acts8@0", "input20"}
    assert "skipped" in first["acts8@0"] and "map_std" in first["input20"]
    capsys.readouterr()
    ptq.main()
    assert capsys.readouterr().out.count("done before, skipped") == 3
    assert json.loads(out.read_text())["variants"] == first


def _ptq_script():
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "ptq_sensitivity.py"
    spec = importlib.util.spec_from_file_location("ptq_sensitivity", script)
    ptq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ptq)
    return ptq


def test_ptq_mixed_variants_change_one_group_each():
    from pfjetlite.ssd.config import GROUPS, check_group_bits

    v = _ptq_script().mixed_variants()
    assert v["mix_base"] == ({"input_bits": 8, "scale": "float"}, [])
    assert {n for n in v if n.startswith("mix_w4@")} == {f"mix_w4@{g}" for g in GROUPS}
    assert {n for n in v if n.startswith("mix_a4@")} == {f"mix_a4@{g}" for g in GROUPS[1:]}  # the stem reads the input
    for name, (over, parts) in v.items():
        cfg = SSDCompressCfg(enabled=True, **over)
        check_group_bits(cfg)
        assert parts == [] and cfg.input_bits == 8 and cfg.scale == "float"
        if "@" in name:
            kind, group = name[4:].split("@")
            bits = over["group_weight_bits" if kind == "w4" else "group_data_bits"]
            assert [g for g, b in zip(GROUPS, bits) if b == 4] == [group], name


def test_ptq_mixed_variants_cost_what_they_quantize():
    from pfjetlite.models.ssd_pq import compress_ssd
    from pfjetlite.ssd.cost import cost_report

    v = _ptq_script().mixed_variants()
    m = trained_like("relu", l2norm=False)
    cost = {n: cost_report(compress_ssd(copy.deepcopy(m), SSDCompressCfg(enabled=True, **v[n][0]), "log1p",
                                        input_shape=SHAPE),
                           input_shape=SHAPE)["total"] for n in ("mix_base", "mix_w4@b5", "mix_a4@b4", "mix_M2")}
    base, w4, a4, m2 = cost["mix_base"], cost["mix_w4@b5"], cost["mix_a4@b4"], cost["mix_M2"]
    assert w4["weight_memory_bits"] < base["weight_memory_bits"] and w4["bops"] < base["bops"]
    assert a4["weight_memory_bits"] == base["weight_memory_bits"] and a4["bops"] < base["bops"]
    assert m2["weight_memory_bits"] < w4["weight_memory_bits"]


def test_ptq_mixed_variants_run_and_log_their_cost(processed_dir, float_init, tmp_path, monkeypatch):
    import sys

    ptq = _ptq_script()
    out = tmp_path / "ptq.json"
    monkeypatch.setattr(sys, "argv", [
        "ptq_sensitivity.py", str(float_init.parent.parent), "--data-root", str(processed_dir), "--limit", "8",
        "--calib-batches", "1", "--workers", "0", "--device", "cpu", "--out", str(out),
        "--variants", "mix_base", "mix_w4@b5", "mix_a4@b4", "mix_M2"])
    ptq.main()
    cost = {n: r["cost"] for n, r in json.loads(out.read_text())["variants"].items()}
    base, w4, a4, m2 = (cost[n] for n in ("mix_base", "mix_w4@b5", "mix_a4@b4", "mix_M2"))
    assert w4["weight_memory_bits"] < base["weight_memory_bits"] and w4["bops"] < base["bops"]
    assert a4["weight_memory_bits"] == base["weight_memory_bits"] and a4["bops"] < base["bops"]
    assert m2["weight_memory_bits"] < w4["weight_memory_bits"]


def test_an_exported_compressed_run_loads_back_as_the_same_model(tmp_path, fake_ssd_run):
    from pfjetlite.models.ssd_pq import calibrate
    from pfjetlite.ssd.config import load_ssd_config
    from pfjetlite.ssd.export import export_ssd_run, load_exported_ssd
    from pfjetlite.ssd.train import build_model, stage_state

    cfg = load_ssd_config(None, ["compress.enabled=true", "run.amp=fp32", "run.tf32=false", "model.act=relu",
                                 "compress.freeze_bn=true", "compress.init=ssd-p-relu/checkpoints/last.pt"])
    cpu = torch.device("cpu")
    torch.manual_seed(0)
    q = build_model(cfg, cpu, from_checkpoint=True)  # as a QAT run's checkpoint is rebuilt
    g = torch.Generator().manual_seed(1)
    calibrate(q, [torch.rand(2, *SHAPE, generator=g) for _ in range(3)], cpu)
    q.eval()
    run = fake_ssd_run(tmp_path / "ssd-p-q", cfg, q, "best", {"pq_stage": stage_state(q)})
    out = export_ssd_run(run, tmp_path / "results" / "ssd-p-q", "abc1234")

    loaded, lcfg, info = load_exported_ssd(out)
    assert lcfg.compress.enabled and info["checkpoint"] == "best"
    x = torch.rand(2, *SHAPE, generator=g)
    with torch.no_grad():
        for a, b in zip(q(x), loaded(x)):
            assert torch.equal(a, b)


def test_early_data_bits_widen_only_the_lanes_before_the_second_pooling():
    """compress.early_data_bits: the empty background of the early maps is one constant per channel; on
    a coarse lane it can sit on a rounding edge and flip the whole map by one step. Wider lanes there make the step
    finer at the same range; every other lane keeps data_bits."""
    from pfjetlite.models.ssd_pq import lane_bits

    base = lane_bits(calibrated(trained_like("relu", False, True), norm="log1p", input_bits=8))
    wide = lane_bits(calibrated(trained_like("relu", False, True), norm="log1p", input_bits=8, early_data_bits=10))
    width = lambda lanes: {n: sum(v) for n, v in lanes.items()}  # noqa: E731
    b, w = width(base), width(wide)
    assert b.keys() == w.keys()
    early = {n for n in b if n.split(".")[0] == "backbone" and 2 <= int(n.split(".")[1]) <= 4}
    changed = {n for n in b if w[n] != b[n]}
    assert len([n for n in early if n.endswith("input_quantizer")]) == 12
    assert {n for n in early if n.endswith("input_quantizer")} <= changed <= early
    assert all(w[n] == b[n] + 2 for n in changed)


def test_a_group_entry_wins_over_early_data_bits():
    """Both options set the lanes of the early blocks: a group's entry decides for the lanes that group reads, and
    early_data_bits fills the groups left null."""
    from pfjetlite.models.ssd_pq import lane_bits

    make = lambda **kw: {n: sum(v) for n, v in lane_bits(  # noqa: E731
        compress(trained_like("relu", False, True), norm="log1p", input_bits=8, **kw)).items()
        if n.endswith("input_quantizer")}
    gd = [None, None, 6, *[None] * 7]  # block 2 only
    early, group, both = make(early_data_bits=10), make(group_data_bits=gd), make(early_data_bits=10, group_data_bits=gd)
    read_by_block_2 = {n for n in group if group[n] == 6}
    assert read_by_block_2 and any(early[n] == 10 for n in read_by_block_2)
    assert both == {n: 6 if n in read_by_block_2 else early[n] for n in early}
    assert 10 in both.values()


def test_gate_headroom_widens_the_range_of_the_gate_only():
    """compress.gate_headroom: the two lanes inside the attention gate (its Conv1d's input and the
    sigmoid's input) get this many integer bits more than calibration gives, at the same width; fixed lanes only."""
    from pfjetlite.models.ssd_pq import calibrate, lane_bits
    from pfjetlite.ssd.config import SSDConfig, validate

    x = torch.rand(2, *SHAPE) * 5
    out = []
    for h in (0, 2):
        q = compress(trained_like("relu", False, True), norm="log1p", dynamic="never", input_bits=8)
        calibrate(q, [x], torch.device("cpu"), gate_headroom=h)
        out.append(lane_bits(q))
    gate = {"neck1.0.conv.input_quantizer", "neck1.0.gate.input_quantizer"}
    for n, (k, i, f) in out[0].items():
        assert out[1][n] == ([k, i + 2, f - 2] if n in gate else [k, i, f]), n
    with pytest.raises(ValueError, match="gate_headroom"):
        validate(SSDConfig(compress=SSDCompressCfg(enabled=True, gate_headroom=2)))  # the tracker would undo it
