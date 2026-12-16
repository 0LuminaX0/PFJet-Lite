"""The jet SSD's inference path in PQuantML layers.

`compress_ssd(model, ccfg, input_norm)` converts a float `JetSSD` (trained or not) in place, in three steps:

1. By hand: every Conv + BatchNorm pair becomes one `PQConv2dBatchNorm` that
   trains on the folded weight (the trained weight and BN state are copied, the bias starts at 0), and
   every PReLU a `PQPReLU` whose slope is quantized and whose output is read by a *signed* lane. The neck gets
   explicit quantizers where its math happens (L2Norm: square, square root, ratio, scale; ECA: the gate and the
   product), since `check_quantization` requires quantized inputs there.
2. `add_compression_layers` for the rest of the inference path: the heads, ECA's Conv1d, the average pools and ReLUs,
   with every lane set through `layer_specific` (signedness, bit widths).
   It matches classes exactly, so it leaves the folded layers alone. The training-only branch stays float.
3. `check_inference_quantization(model)` must return True (tests/test_ssd_pq.py).

Lanes: a data lane holds `bits` in total, `k` = 1 if signed; its integer bits come from the data (tracker) and the
rest are fractional. Weights: k = 1, per channel; the folded weights' integer bits follow the tensor.
"""
from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")  # PQuantML picks its backend at import time

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from pfjetlite.ssd.config import GROUPS, check_group_bits  # noqa: E402

from .ssd_torch import ECA, INPUT_SHAPE, DropBlock2d, JetSSD, L2Norm  # noqa: E402

SIGNED_NORMS = ("event_std",)  # input scalings with negative values (empty cells = -mean/std)


def _pq():
    """Import PQuantML lazily: the float training never needs it."""
    from pquant.core import preset_configs
    from pquant.core.torch.activations import PQActivation
    from pquant.core.torch.layers import PQConv2dBatchNorm, add_compression_layers
    from pquant.core.torch.quantizer import Quantizer

    return preset_configs, PQActivation, PQConv2dBatchNorm, add_compression_layers, Quantizer


def lane(bits: int, signed: bool) -> tuple[int, int, int]:
    """(k, i, f) of a data lane `bits` wide; i = 0 at the start, the tracker moves it (f follows)."""
    k = 1 if signed else 0
    return k, 0, int(bits) - k


def weight_lane(bits: int) -> tuple[int, int, int]:
    return 1, 0, int(bits) - 1


def pq_config(ccfg, enable_quantization: bool = True, epochs: int = 100):
    """PQuantML config: the preset `quantized` (or `quantized_structured_pruning` for `pruning: pdp`, whose ramp
    reaches the target over the `epochs` of the main stage) with our widths, granularity, dynamic mode and decay."""
    preset_configs, *_ = _pq()
    common = dict(granularity=ccfg.granularity, data_bits=lane(ccfg.data_bits, False),
                  weight_bits=weight_lane(ccfg.weight_bits), dynamic_data_mode=ccfg.dynamic)
    if getattr(ccfg, "pruning", None) == "pdp":
        cfg = preset_configs.quantized_structured_pruning(ccfg.sparsity, epochs=epochs, **common)
    else:
        cfg = preset_configs.quantized(**common)
    qp = cfg.quantization_parameters
    qp.dynamic_data_i_decay = float(ccfg.i_decay)
    qp.enable_quantization = bool(enable_quantization)
    cfg.training_parameters.pretraining_epochs = int(ccfg.pretraining_epochs)
    cfg.training_parameters.fine_tuning_epochs = int(ccfg.fine_tuning_epochs)
    return cfg


def _data_quantizer(cfg, bits: int, signed: bool):
    *_, Quantizer = _pq()
    qp = cfg.quantization_parameters
    k, i, f = lane(bits, signed)
    return Quantizer(k=k, i=i, f=f, overflow=qp.overflow_mode_data, round_mode=qp.round_mode, is_heterogeneous=False,
                     is_data=True, granularity="per_tensor", dynamic_data_mode=qp.dynamic_data_mode,
                     i_decay=qp.dynamic_data_i_decay)


class _Lanes(nn.Module):
    """Shared by the hand-made modules: quantize only when the config enables quantization."""

    enable_quantization = True

    def q(self, name: str, x: torch.Tensor) -> torch.Tensor:
        return getattr(self, name)(x) if self.enable_quantization else x


class PQPReLU(_Lanes):
    """PReLU with its per-channel slope on a weight lane (a fixed-point multiply in hardware). Its output is
    signed, so the next layer reads it through a signed lane."""

    def __init__(self, prelu: nn.PReLU, cfg, bits: int):
        super().__init__()
        *_, Quantizer = _pq()
        qp = cfg.quantization_parameters
        self.weight = nn.Parameter(prelu.weight.detach().clone())
        k, i, f = weight_lane(bits)
        self.q_slope = Quantizer(k=k, i=i, f=f, overflow=qp.overflow_mode_parameters, round_mode=qp.round_mode,
                                 is_heterogeneous=False, is_data=False, granularity="per_tensor")
        self.enable_quantization = qp.enable_quantization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.prelu(x, self.q("q_slope", self.weight))


class PQL2Norm(_Lanes):
    """x / ||x||_2 * scale with a lane on every intermediate: the input (data lane), the square, the norm, the ratio
    and the learned scale (all `inner_bits`, the scale on a dynamic lane since it sits near 20)."""

    def __init__(self, l2: L2Norm, cfg, data_bits: int, inner_bits: int, signed: bool):
        super().__init__()
        self.weight = nn.Parameter(l2.weight.detach().clone())
        self.eps = l2.eps
        self.q_in = _data_quantizer(cfg, data_bits, signed)
        self.q_sq = _data_quantizer(cfg, inner_bits, False)
        self.q_norm = _data_quantizer(cfg, inner_bits, False)
        self.q_ratio = _data_quantizer(cfg, inner_bits, True)
        self.q_scale = _data_quantizer(cfg, inner_bits, True)
        self.enable_quantization = cfg.quantization_parameters.enable_quantization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.q("q_in", x)
        # ||x|| >= max_c |x_c| holds exactly in float; after rounding (a square lane can round every channel to 0)
        # it bounds the ratio to [-1, 1] instead of dividing by ~0. The sum is clamped before the square root so its
        # gradient stays finite, and clamp (not + eps) keeps the division's inputs on quantized lanes.
        s = self.q("q_sq", x.pow(2)).sum(1, keepdim=True).clamp_min(self.eps**2)
        norm = torch.maximum(self.q("q_norm", s.sqrt()), x.abs().amax(1, keepdim=True)).clamp_min(self.eps)
        return self.q("q_ratio", x / norm) * self.q("q_scale", self.weight)[None, :, None, None]


class PQECA(_Lanes):
    """ECA with the input on a data lane, the 1-D conv as a PQ layer (converted by add_compression_layers), the sigmoid
    as a PQActivation with quantized input and output, and the product of two quantized values."""

    def __init__(self, eca: ECA, cfg, data_bits: int, signed: bool):
        super().__init__()
        _, PQActivation, *_ = _pq()
        self.conv = eca.conv  # nn.Conv1d -> PQConv1d by add_compression_layers
        self.q_in = _data_quantizer(cfg, data_bits, signed)
        self.gate = PQActivation(cfg, torch.sigmoid, in_quant_bits=lane(data_bits, True),
                                 out_quant_bits=lane(data_bits, False), quantize_input=True, quantize_output=True)
        self.enable_quantization = cfg.quantization_parameters.enable_quantization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.q("q_in", x)
        a = self.gate(self.conv(x.mean((2, 3))[:, None]))[:, 0]
        return x * a[:, :, None, None]


_FOLD = None


def fold_class():
    """PQConv2dBatchNorm whose pruned output channels output exactly 0. The library's fold keeps a masked channel's
    folded bias, (b - mean) * gain + beta, so the channel still emits a constant and cannot be removed; here the
    channel's mask multiplies its output in training and its deployed bias. The mask is PDP's: the stored one in
    pretraining and fine-tuning, the one computed from the weight in the main stage (as `PDP.forward`).

    A depthwise fold that reads a pruned fold's channels `follow`s it: it takes that fold's mask (detached) the same
    way, since its input there is 0 but its folded bias would still emit a constant. A pruned channel is then 0 up to
    the next pointwise layer, and the export removes it from both folds exactly (`pfjetlite.ssd.channels`)."""
    global _FOLD
    if _FOLD is None:
        *_, PQConv2dBatchNorm, _, _ = _pq()

        class PQFoldConv2d(PQConv2dBatchNorm):
            def channel_mask(self) -> torch.Tensor:
                pl = self.pruning_layer
                m = pl.mask if (pl._is_pretraining or pl._is_finetuning) else pl._compute_mask(self._weight)
                return m.reshape(-1)

            def follow(self, parent) -> None:
                object.__setattr__(self, "_mask_parent", parent)  # a reference, not a submodule (no state twice)

            def output_mask(self) -> torch.Tensor | None:
                if self.enable_pruning:
                    return self.channel_mask()
                parent = self.__dict__.get("_mask_parent")
                if parent is not None and parent.enable_pruning:
                    return parent.channel_mask().detach()
                return None

            def _fold(self, quantize=True, prune=True, original_order=False):
                w, b, b_pre = super()._fold(quantize, prune, original_order)
                m = self.output_mask() if prune and b is not None else None
                if m is not None:
                    b = b * m.to(b.dtype)
                return w, b, b_pre

            def forward(self, x):
                y = super().forward(x)
                if self.training and not self.freeze_statistics and not self._final_compression_done:
                    m = self.output_mask()
                    if m is not None:
                        y = y * m.to(y.dtype)[None, :, None, None]
                return y

        _FOLD = PQFoldConv2d
    return _FOLD


def _fold(conv: nn.Conv2d, bn: nn.BatchNorm2d, cfg, in_bits, w_bits: int, bias_bits: int, prune: bool = False):
    pruning = cfg.pruning_parameters.pruning_method is not None
    layer = fold_class()(cfg, conv.in_channels, conv.out_channels, conv.kernel_size, stride=conv.stride,
                         padding=conv.padding, dilation=conv.dilation, groups=conv.groups, bias=True,
                         quantize_input=True, in_quant_bits=in_bits, weight_quant_bits=weight_lane(w_bits),
                         bias_bits=bias_bits, eps=bn.eps, momentum=bn.momentum, enable_pruning=pruning and prune)
    layer = layer.to(conv.weight.device)
    with torch.no_grad():
        layer._weight.copy_(conv.weight)
        layer._bias.zero_()
        for name in ("weight", "bias"):
            getattr(layer.bn_out, name).copy_(getattr(bn, name))
        for name in ("running_mean", "running_var", "num_batches_tracked"):
            getattr(layer.bn_out, name).copy_(getattr(bn, name))
    return layer


class _Inference(nn.Module):
    """A view of the inference modules, so PQuantML's layer names read `backbone.N`, `neck1.N`, `head1.loc`."""

    def __init__(self, model: JetSSD):
        super().__init__()
        self.backbone, self.neck1, self.head1 = model.backbone, model.neck1, model.head1

    def forward(self, x):
        return self.head1(self.neck1(self.backbone(x)))


def _convert_block(seq: nn.Sequential, cfg, in_bits_first, ccfg, signed: bool, w_bits: int, stem: bool = False,
                   last: bool = False, in_bits_inner=None):
    """Conv, BN, [DropBlock], act (stem) or Conv, BN, act, Conv, BN, act (dw block) -> folds and activations. Every
    fold's weights take `w_bits`; the first fold reads `in_bits_first`, the next one `in_bits_inner` (default: a
    `data_bits` lane). Only the pointwise folds (and the stem's, with `prune: pointwise_stem`) may be pruned: a
    depthwise channel follows the pointwise channel before it (removed together at export). The `last` block's
    output is never pruned: it feeds the neck (ECA mixes neighbouring channels, so a removed channel would change it),
    the heads and the training-only branch."""
    mods, out, in_bits = list(seq), [], in_bits_first
    if in_bits_inner is None:
        in_bits_inner = lane(ccfg.data_bits, signed)
    i = 0
    while i < len(mods):
        conv, bn = mods[i], mods[i + 1]
        assert isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d), (type(conv), type(bn))
        prunable = (ccfg.prune == "pointwise_stem") if stem else conv.groups == 1 and not last
        out.append(_fold(conv, bn, cfg, in_bits, w_bits, ccfg.bias_bits, prune=prunable))
        i += 2
        if i < len(mods) and isinstance(mods[i], DropBlock2d):
            out.append(mods[i])
            i += 1
        act = mods[i]
        out.append(PQPReLU(act, cfg, ccfg.weight_bits) if isinstance(act, nn.PReLU) else act)
        i += 1
        in_bits = in_bits_inner
    return nn.Sequential(*out)


def compress_ssd(model: JetSSD, ccfg, input_norm: str, enable_quantization: bool = True,
                 input_shape=INPUT_SHAPE, epochs: int = 100) -> JetSSD:
    """Convert the inference path of `model` (in place; returned for convenience). `ccfg` is an SSDCompressCfg,
    `input_norm` the data scaling (sets the input lane's sign), `epochs` the main stage's length (PDP's ramp). Ends with one build pass on zeros of `input_shape`
    (eval mode, no gradients): PQuantML creates a layer's quantizers at its first forward pass, in the layer's mode,
    and records the input size for EBOPs, so the build must happen once, at the real size, before calibration or
    training."""
    if getattr(model, "pq_config", None) is not None:
        raise ValueError("model is already compressed")
    _, _, _, add_compression_layers, _ = _pq()
    cfg = pq_config(ccfg, enable_quantization, epochs)
    prelu = any(isinstance(m, nn.PReLU) for m in model.backbone.modules())
    signed = prelu  # PReLU outputs are signed; ReLU outputs are not
    check_group_bits(ccfg)
    edge_w = ccfg.edge_weight_bits or ccfg.weight_bits
    edge_d = ccfg.edge_data_bits or ccfg.data_bits
    in_lane = lane(ccfg.input_bits, input_norm in SIGNED_NORMS)
    pools = [i for i, m in enumerate(model.backbone) if isinstance(m, nn.AvgPool2d)]
    blocks = [i for i, m in enumerate(model.backbone) if isinstance(m, nn.Sequential)]  # group g is backbone[blocks[g]]
    heads = len(GROUPS) - 1
    if len(blocks) != heads:
        raise ValueError(f"expected a stem and {heads - 1} blocks, got {len(blocks)} backbone blocks")
    gw = list(ccfg.group_weight_bits or [None] * len(GROUPS))
    gd = list(ccfg.group_data_bits or [None] * len(GROUPS))

    def w_of(g: int) -> int:  # weight bits of group g (edge_weight_bits for the stem and heads without a group list)
        return gw[g] if gw[g] is not None else edge_w if g in (0, heads) else ccfg.weight_bits

    def own(g: int) -> int:  # without a group entry: the blocks between the first two poolings work on the early maps,
        early = ccfg.early_data_bits is not None and pools[0] < blocks[g] < pools[1]
        return ccfg.early_data_bits if early else ccfg.data_bits

    def d_of(g: int, default: int) -> int:  # width of a lane read by group g; the neck (g > heads) has no entry
        return gd[g] if g <= heads and gd[g] is not None else default

    def reader(idx: int) -> int:  # the group that reads the output of backbone module idx (heads + 1: the neck)
        return next((g for g, b in enumerate(blocks) if b > idx), heads + 1)

    # 1. by hand: folds, PReLU, neck
    new = []
    producer = None  # the last fold of the previous block: the one whose channels the next depthwise fold reads
    for idx, m in enumerate(model.backbone):
        if isinstance(m, nn.Sequential):
            g = blocks.index(idx)
            if g == 0:
                block = _convert_block(m, cfg, in_lane, ccfg, signed, w_of(0), stem=True)
            else:
                first_in = d_of(g, edge_d if g == 1 and ccfg.edge_data_bits else own(g))
                block = _convert_block(m, cfg, lane(first_in, signed), ccfg, signed, w_of(g), last=g == heads - 1,
                                       in_bits_inner=lane(d_of(g, own(g)), signed))
            folds = [x for x in block if isinstance(x, fold_class())]
            if producer is not None and producer.enable_pruning and folds[0].groups > 1:
                folds[0].follow(producer)
            producer = folds[-1]
            new.append(block)
        else:
            new.append(m)  # pools: converted by add_compression_layers
    model.backbone = nn.Sequential(*new)
    neck = []
    for m in model.neck1:
        if isinstance(m, L2Norm):
            neck.append(PQL2Norm(m, cfg, ccfg.data_bits, ccfg.inner_bits, signed))
        elif isinstance(m, ECA):
            neck.append(PQECA(m, cfg, ccfg.data_bits, signed or any(isinstance(x, L2Norm) for x in model.neck1)))
        else:
            raise TypeError(f"unknown neck module {type(m).__name__}")
    model.neck1 = nn.Sequential(*neck)

    # 2. add_compression_layers for the heads, ECA's Conv1d, pools and ReLUs, every lane set by layer_specific
    head_in_signed = signed or any(isinstance(m, PQL2Norm) for m in neck)  # ECA keeps its input's sign
    spec = cfg.quantization_parameters.layer_specific

    def data(bits, sgn, quantize=True):
        k, i, f = lane(bits, sgn)
        return {"quantize": quantize, "keep_negatives": k, "integer_bits": i, "fractional_bits": f}

    def weights(bits):
        k, i, f = weight_lane(bits)
        return {"keep_negatives": k, "integer_bits": i, "fractional_bits": f}

    never_pruned = cfg.pruning_parameters.disable_pruning_for_layers  # heads and ECA's conv
    for name in ("loc", "cls", "reg"):
        never_pruned.append(f"head1.{name}")
        head_in = gd[heads] if gd[heads] is not None else edge_d
        spec[f"head1.{name}"] = {"input": data(head_in, head_in_signed), "weight": weights(w_of(heads)),
                                 "output": data(ccfg.head_bits, True)}
    for j, m in enumerate(model.neck1):
        if isinstance(m, PQECA):
            never_pruned.append(f"neck1.{j}.conv")
            spec[f"neck1.{j}.conv"] = {"input": data(ccfg.data_bits, True), "weight": weights(ccfg.weight_bits),
                                       "output": data(ccfg.data_bits, True, quantize=False)}
    for idx, m in enumerate(model.backbone):  # a lane takes the width of the group that reads it
        if isinstance(m, nn.AvgPool2d):
            b = d_of(reader(idx), ccfg.data_bits)
            spec[f"backbone.{idx}"] = {"input": data(b, signed), "output": data(b, signed, False)}
        elif isinstance(m, nn.Sequential):
            relus = [j for j, a in enumerate(m) if isinstance(a, nn.ReLU)]
            for j in relus:  # the activation's lane: unsigned, exactly as wide as its reader's
                g = blocks.index(idx)
                b = d_of(g if j != relus[-1] else reader(idx), own(g))  # inside the block, or its output
                spec[f"backbone.{idx}.{j}"] = {"input": data(b, False), "output": data(b, False, False)}
    view = _Inference(model)
    add_compression_layers(view, cfg)
    model.backbone, model.neck1, model.head1 = view.backbone, view.neck1, view.head1
    for name in ("loc", "cls", "reg"):  # quantize_output comes from layer_specific's "output.quantize"
        assert getattr(model.head1, name).quantize_output
    model.pq_config = cfg
    was = model.training
    dev = next(model.parameters()).device
    # The build pass runs on the CPU: PQuantML creates a layer's lanes on the default device and uses them at once,
    # which fails for per-channel lanes of a layer on the GPU. Then everything moves to the model's device.
    model.cpu().eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape), with_aux=False)
    # after the build pass, which creates the lanes PQuantML builds lazily (activations, fold biases)
    for q in quantizers(model):
        q.pow2_scale = ccfg.scale == "pow2"
    model.to(dev)
    model.train(was)
    return model


def inference_view(model: JetSSD) -> nn.Module:
    return _Inference(model)


def check_inference_quantization(model: JetSSD):
    """PQuantML's check_quantization on the inference path (in eval mode): True, or the list of problems."""
    from pquant.core.torch.tracing import check_quantization

    view = _Inference(model)
    was = model.training
    view.eval()
    try:
        return check_quantization(view)
    finally:
        model.train(was)


def quantizers(model: nn.Module):
    *_, Quantizer = _pq()
    return [m for m in model.modules() if isinstance(m, Quantizer)]


@torch.no_grad()
def calibrate(model: JetSSD, batches, device, quantile: float = 1.0, gate_headroom: int = 0) -> None:
    """Set every lane's range from data without training: layers in eval mode (BN running statistics, the deployed
    fold), quantizers in training mode (the tracker and the per-channel weight ranges move). Then everything in eval.
    Fixed lanes (`dynamic: never`) have no tracker: they take the `quantile` of |x| instead (calibrate_percentile).
    `gate_headroom` then adds integer bits to the attention gate's two inner lanes, whose values grow during QAT."""
    if any(m.is_data and m.dynamic_data_mode == "never"
           for m in _Inference(model).modules() if type(m).__name__ == "Quantizer"):
        calibrate_percentile(model, batches, device, quantile=quantile)
        for eca in (m for m in model.neck1 if isinstance(m, PQECA)):
            for q in (eca.conv.input_quantizer, eca.gate.input_quantizer) if gate_headroom else ():
                width, i = float(q.b.max() - q.k.max()), float(q.i.max()) + gate_headroom
                q.set_quantization_bits(i, width - i)
        return
    model.eval()
    qs = quantizers(model)
    for q in qs:
        q.train()
    for x in batches:
        model(x.to(device), with_aux=False)
    model.eval()


def lane_bits(model: JetSSD) -> dict:
    """[k, i, f] of every data lane on the inference path, for the per-epoch log (data ranges come from the data)."""
    out = {}
    for name, m in _Inference(model).named_modules():
        if type(m).__name__ == "Quantizer" and getattr(m, "is_data", False):
            k, i, f = m.get_quantization_bits()
            out[name] = [float(k.max()), float(i.max()), float(f.min())]
    return out


@torch.no_grad()
def calibrate_percentile(model: JetSSD, batches, device, quantile: float = 0.9999, sample: int = 1_000_000) -> dict:
    """Fixed data ranges from a quantile of |x| instead of the batch maximum: every data lane on the inference path
    gets the integer bits that hold the `quantile` of its inputs over `batches` (values above saturate, SAT), and
    stops following the data (`dynamic_data_mode = never`). Weights keep their own ranges. Returns {lane: i}.
    During the pass every data lane passes its input through unquantized, so each lane is measured on the values
    its upstream lanes would carry at full range, not clipped by their ranges before calibration."""
    view = _Inference(model)
    lanes = {n: m for n, m in view.named_modules() if type(m).__name__ == "Quantizer" and m.is_data}
    seen: dict = {n: [] for n in lanes}

    def hook(name):
        def f(mod, args, out):
            x = args[0].detach().abs().flatten().float()
            if quantile >= 1:  # the exact maximum, not one of a sample
                seen[name].append(x.max().item())
            else:
                if x.numel() > sample:
                    x = x[torch.randint(x.numel(), (sample,), device=x.device)]
                seen[name].append(torch.quantile(x, quantile).item())
            return args[0]  # pass-through
        return f

    handles = [m.register_forward_hook(hook(n)) for n, m in lanes.items()]
    model.eval()
    try:
        for x in batches:
            model(x.to(device), with_aux=False)
    finally:
        for h in handles:
            h.remove()
    out = {}
    for n, m in lanes.items():
        if not seen[n]:
            continue
        top = max(seen[n])
        width = float(m.b.max() - m.k.max())
        if m.pow2_scale:
            i = float(torch.ceil(torch.log2(torch.tensor(top + 1e-6))))
        else:  # float scale: the largest |x| on the top code, 2**i - 2**(i - width)
            i = float(m._exact_bits(torch.tensor(top), torch.tensor(width)))
        i = min(max(i, -8.0), width)
        m.set_quantization_bits(i, width - i)
        m.dynamic_data_mode = "never"
        out[n] = i
    return out
