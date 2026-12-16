"""Configuration of an SSD run: a YAML file with `task: ssd`, strictly validated (an unknown key is an error).
Defaults reproduce PF-Jet-SSD's recipe on the dedup split (pfjetlite.data.splits)."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from pfjetlite.models.ssd_torch import WIDTHS_J
from pfjetlite.train.config import _build, _coerce


@dataclass
class SSDDataCfg:
    root: str = "data/processed/jet_ssd_v1"
    scheme: str = "dedup"  # dedup: train SSD_0 (30k), val SSD_3 (12k), test SSD_6 (90k), PF-Jet-SSD's roles
    channels: list[str] = field(default_factory=lambda: ["EFlowTrack", "EFlowPhoton", "EFlowNeutralHadron"])
    top_w: str = "keep"  # keep: the W labels inside top jets are W/Z targets, as in PF-Jet-SSD; drop
    norm: str = "event_std"  # event_std (PF-Jet-SSD) | channel_max (needs scale) | log1p
    scale: list[float] | None = None  # per channel, for norm channel_max
    pt_scale: str = "event_max"  # event_max (PF-Jet-SSD: pT / the event's largest cell) or a number in GeV, e.g. "1000"
    augment: bool = True  # eta and phi flips, p = 0.5 each
    repeat: int = 3  # passes over the training events per epoch: 3 = one PF-Jet-SSD epoch (3 identical files)
    train_limit: int | None = None
    val_limit: int | None = None
    workers: int = 8
    warm_cache: bool = True


@dataclass
class SSDModelCfg:
    widths: list[int] = field(default_factory=lambda: list(WIDTHS_J))  # J; P = models.ssd_torch.WIDTHS_P
    act: str = "prelu"  # prelu | relu
    l2norm: bool = True
    attention: bool = True
    dropblock: float = 0.1
    aux: bool = True  # the training-only second grid (23 x 24)
    n_classes: int = 4  # bg, top, W/Z, H


@dataclass
class SSDLossCfg:
    threshold: float = 0.5  # IoU for a prior to take a jet
    neg_pos: int = 3  # hard background priors per matched prior
    label_smoothing: float = 0.1
    cls: str = "sigmoid"  # sigmoid: per-class BCE, as PF-Jet-SSD trains | softmax: cross-entropy
    weights: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])  # loc, cls, pT


@dataclass
class DetectCfg:
    conf: float = 0.01
    nms: float = 0.25
    top_k: int = 100
    score: str = "softmax"  # softmax (PF-Jet-SSD's Detect) | sigmoid (as trained)
    max_distance: float = 0.1  # image fractions; a detection within it is at the right place


@dataclass
class SSDOptimCfg:
    optimizer: str = "sgd"  # sgd | adamw
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 5e-4
    batch_size: int = 25
    epochs: int = 100
    milestones: list[int] = field(default_factory=lambda: [20, 30, 50, 60, 70, 80, 90])  # lr x gamma at each
    gamma: float = 0.5
    grad_clip: float | None = None


@dataclass
class SSDRunCfg:
    name: str = "ssd"
    out_dir: str = "runs"
    seed: int = 0
    device: str = "cuda"
    amp: str = "bf16"  # bf16 | fp16 | fp32
    tf32: bool = True
    channels_last: bool = True  # with bf16: 433 / 237 img/s for P / J (RTX 3090), vs 335 / 173 without
    save_every_epoch: bool = False
    select: str = "pfjet"  # best.pt by the val mAP of: pfjet (PF-Jet-SSD's evaluator) | standard (ssd.ap)
    log_every: int = 200
    eval_every: int = 1
    # BN statistics recomputed with DropBlock off on this many fixed training events (no augmentation): before every
    # val evaluation of a float run, and in the float init before compression (pfjetlite.ssd.bn). 0 = off: the stored
    # statistics come from training with DropBlock on
    bn_recal_events: int = 10000


@dataclass
class SSDCompressCfg:
    """PQuantML compression of the inference path (pfjetlite.models.ssd_pq). Off by default (a float run). Bit widths
    are totals, sign included; integer bits follow the data (`dynamic: training`) or the folded weights."""
    enabled: bool = False
    init: str | None = None  # float checkpoint to start from (a best.pt or a shipped model.pt); None = as built
    weight_bits: int = 8  # weights: k=1, the rest fractional; per channel (granularity)
    data_bits: int = 8  # activations: signed after PReLU (k=1), unsigned after ReLU (k=0)
    input_bits: int = 16  # the model input: signed under event_std, unsigned under log1p / channel_max
    head_bits: int = 8  # the head outputs (quantize_output)
    edge_weight_bits: int | None = None  # stem and heads, if different (mixed precision); None = weight_bits
    edge_data_bits: int | None = None  # input lanes of the first depthwise layer and of the heads; None = data_bits
    early_data_bits: int | None = None  # data lanes before the second pooling, where the empty background can flip a
    # coarse lane by one step for the whole map; None = data_bits
    # Mixed precision per group: 10 entries, GROUPS order (stem, blocks 1-8, heads); null = as without
    # the list. A group's weight bits are its convolutions' weights (both folds of a block). A group's data bits are
    # every data lane its convolutions read: its first fold's input, the lane between its folds, and the activation
    # and pool lanes that produce its input (a lane belongs to the tensor's reader). The stem's data entry must be
    # null (its input lane is input_bits); the neck keeps data_bits. Not together with edge_weight_bits/edge_data_bits.
    group_weight_bits: list[int | None] | None = None
    group_data_bits: list[int | None] | None = None
    inner_bits: int = 16  # the lanes inside L2Norm (square, sum, square root, ratio, scale)
    bias_bits: int = 16  # the folded bias lane (PQConv2dBatchNorm bias_bits)
    granularity: str = "per_channel"  # weights only: data lanes are per tensor in PQuantML
    scale: str = "pow2"  # pow2: every range 2**ceil(log2 max|x|), fixed point | float: max|x| on the top code
    dynamic: str = "training"  # training: data ranges from a tracker during training | never: fixed ranges
    i_decay: float = 0.01  # the tracker's decay of integer bits per step (PQuantML dynamic_data_i_decay)
    pretraining_epochs: int = 0  # PQuantML stages: pretraining (pruning budget after it), main = optim.epochs,
    fine_tuning_epochs: int = 0  # fine-tuning (fixed masks)
    calibration_batches: int = 0  # > 0: before training, set the data ranges from this many training batches
    calibration_quantile: float = 1.0  # dynamic never: each lane fixed at this quantile of |x| (1.0 = max)
    gate_headroom: int = 0  # dynamic never: integer bits added to the two lanes inside the attention gate
    freeze_bn: bool = False  # every fold trains on its deployed function (running BN statistics) throughout
    pruning: str | None = None  # "pdp": PQuantML's structured PDP on output channels
    sparsity: float = 0.0  # PDP's global target: the fraction of the prunable layers' output channels removed
    prune: str = "pointwise"  # the prunable folds: pointwise | pointwise_stem; never depthwise, heads, ECA


@dataclass
class SSDDistillCfg:
    """Distillation from a trained teacher (pfjetlite.ssd.distill); on when `teacher` is set. Added to the multibox
    loss, both per matched prior as it is: T^2 KL(teacher || student) of the softmax over the classes on the grid-1
    cells the multibox class term reads (`cells`), and smooth-L1 between the student's and the teacher's offsets and
    pT on the cells where the teacher sees a jet (1 - p(background) > jet_threshold)."""
    teacher: str | None = None  # a checkpoint (e.g. ssd-j-hw/checkpoints/best.pt): same input scaling
    weight: float = 1.0  # of the class term
    box_weight: float = 1.0  # of the offset and pT term
    temperature: float = 2.0
    feature_weight: float = 0.0  # spatial attention transfer
    jet_threshold: float = 0.5
    cells: str = "scored"  # the class term's cells: scored (the multibox loss's matches and hard negatives) | all


@dataclass
class SSDConfig:
    task: str = "ssd"
    data: SSDDataCfg = field(default_factory=SSDDataCfg)
    model: SSDModelCfg = field(default_factory=SSDModelCfg)
    loss: SSDLossCfg = field(default_factory=SSDLossCfg)
    detect: DetectCfg = field(default_factory=DetectCfg)
    optim: SSDOptimCfg = field(default_factory=SSDOptimCfg)
    run: SSDRunCfg = field(default_factory=SSDRunCfg)
    compress: SSDCompressCfg = field(default_factory=SSDCompressCfg)
    distill: SSDDistillCfg = field(default_factory=SSDDistillCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


GROUPS = ("stem", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "heads")  # the entries of group_*_bits


def check_group_bits(c: SSDCompressCfg) -> None:
    """Raise ValueError if `group_weight_bits` / `group_data_bits` are malformed or clash with `edge_*`."""
    for name in ("group_weight_bits", "group_data_bits"):
        v = getattr(c, name)
        if v is None:
            continue
        if not isinstance(v, (list, tuple)) or len(v) != len(GROUPS):
            raise ValueError(f"compress.{name}: {len(GROUPS)} entries, one per group {list(GROUPS)}, got {v!r}")
        for g, b in zip(GROUPS, v):
            if b is not None and (isinstance(b, bool) or not isinstance(b, int) or not 2 <= b <= 32):
                raise ValueError(f"compress.{name}[{g}]: an integer between 2 and 32 or null, got {b!r}")
    if c.group_data_bits is not None and c.group_data_bits[0] is not None:
        raise ValueError("compress.group_data_bits[stem] must be null: the stem's input lane is input_bits")
    if (c.group_weight_bits is not None or c.group_data_bits is not None) and \
            (c.edge_weight_bits is not None or c.edge_data_bits is not None):
        raise ValueError("compress: group_weight_bits/group_data_bits replace edge_weight_bits/edge_data_bits; set one")


def pt_scale_value(cfg: SSDConfig):
    s = cfg.data.pt_scale
    return s if s == "event_max" else float(s)


def validate(cfg: SSDConfig) -> None:
    from pfjetlite.data.geometry import CHANNELS_ALL
    from pfjetlite.data.splits import SCHEMES

    from .data import NORMS

    d, m, o = cfg.data, cfg.model, cfg.optim
    if cfg.task != "ssd":
        raise ValueError("task must be ssd")
    if d.scheme not in SCHEMES:
        raise ValueError(f"data.scheme must be one of {SCHEMES}")
    if not d.channels or not set(d.channels) <= set(CHANNELS_ALL):
        raise ValueError(f"data.channels must be a non-empty subset of {CHANNELS_ALL}")
    if d.top_w not in ("keep", "drop"):
        raise ValueError("data.top_w must be keep or drop")
    if d.norm not in NORMS:
        raise ValueError(f"data.norm must be one of {NORMS}")
    if d.norm == "channel_max" and (d.scale is None or len(d.scale) != len(d.channels) or min(d.scale) <= 0):
        raise ValueError("data.norm channel_max needs data.scale: one positive value per channel")
    if d.pt_scale != "event_max":
        try:
            assert float(d.pt_scale) > 0
        except (ValueError, AssertionError):
            raise ValueError("data.pt_scale must be event_max or a positive number") from None
    if d.repeat < 1:
        raise ValueError("data.repeat must be >= 1")
    if len(m.widths) != 11 or min(m.widths) < 1:
        raise ValueError("model.widths needs 11 positive widths")
    if m.act not in ("prelu", "relu") or not 0 <= m.dropblock < 1 or m.n_classes != 4:
        raise ValueError("model: act prelu|relu, 0 <= dropblock < 1, n_classes 4 (bg, top, W/Z, H)")
    if cfg.detect.score not in ("softmax", "sigmoid"):
        raise ValueError("detect.score must be softmax or sigmoid")
    if cfg.loss.cls not in ("sigmoid", "softmax"):
        raise ValueError("loss.cls must be sigmoid or softmax")
    if cfg.run.select not in ("pfjet", "standard"):
        raise ValueError("run.select must be pfjet or standard")
    if len(cfg.loss.weights) != 3:
        raise ValueError("loss.weights: loc, cls, pT")
    if o.optimizer not in ("sgd", "adamw") or o.epochs < 1 or o.batch_size < 1 or o.lr <= 0:
        raise ValueError("optim: optimizer sgd|adamw, epochs and batch_size >= 1, lr > 0")
    if cfg.run.amp not in ("bf16", "fp16", "fp32") or cfg.run.eval_every < 1:
        raise ValueError("run: amp bf16|fp16|fp32, eval_every >= 1")
    if cfg.run.bn_recal_events < 0:
        raise ValueError("run.bn_recal_events must be >= 0")
    c = cfg.compress
    if c.enabled:
        bits = [c.weight_bits, c.data_bits, c.input_bits, c.head_bits, c.inner_bits, c.bias_bits,
                *(b for b in (c.edge_weight_bits, c.edge_data_bits, c.early_data_bits) if b is not None)]
        if min(bits) < 2 or max(bits) > 32:
            raise ValueError("compress: every bit width must be between 2 and 32")
        if c.granularity not in ("per_channel", "per_tensor") or c.dynamic not in ("training", "never"):
            raise ValueError("compress: granularity per_channel|per_tensor, dynamic training|never")
        if c.scale not in ("pow2", "float"):
            raise ValueError("compress.scale: pow2|float")
        check_group_bits(c)
        if min(c.pretraining_epochs, c.fine_tuning_epochs, c.calibration_batches) < 0 or not 0 <= c.i_decay:
            raise ValueError("compress: epochs, calibration_batches and i_decay must be >= 0")
        if not 0 < c.calibration_quantile <= 1:
            raise ValueError("compress.calibration_quantile must be in (0, 1]")
        if c.dynamic == "never" and c.calibration_batches < 1:
            raise ValueError("compress.dynamic never fixes the data ranges: it needs calibration_batches > 0 to set them")
        if c.gate_headroom < 0 or (c.gate_headroom and c.dynamic != "never"):
            raise ValueError("compress.gate_headroom must be >= 0 and needs dynamic never (the tracker resets the lanes)")
        if cfg.run.amp != "fp32":
            raise ValueError("compress needs run.amp: fp32 (the quantizers are exact only in fp32)")
        if c.pruning not in (None, "pdp") or c.prune not in ("pointwise", "pointwise_stem"):
            raise ValueError("compress: pruning null|pdp, prune pointwise|pointwise_stem")
        if c.pruning == "pdp" and not (0 < c.sparsity < 1 and c.pretraining_epochs >= 1):
            raise ValueError("compress.pruning pdp needs 0 < sparsity < 1 and pretraining_epochs >= 1 (the budget is "
                             "set from the weights after pretraining)")
    elif c.pruning is not None or c.freeze_bn:
        raise ValueError("compress.pruning and compress.freeze_bn need compress.enabled")
    k = cfg.distill
    if not 0 <= k.feature_weight < float("inf"):
        raise ValueError("distill.feature_weight must be finite and non-negative")
    if k.feature_weight > 0 and k.teacher is None:
        raise ValueError("Feature KD requires a teacher")
    if k.teacher is not None and not (k.temperature > 0 and k.weight >= 0 and k.box_weight >= 0
                                      and 0 < k.jet_threshold < 1):
        raise ValueError("distill: temperature > 0, weights >= 0, 0 < jet_threshold < 1")
    if k.cells not in ("scored", "all"):
        raise ValueError("distill.cells: scored | all")


def ssd_config_from_dict(raw: dict) -> SSDConfig:
    cfg = _build(SSDConfig, raw, "config")
    validate(cfg)
    return cfg


def load_ssd_config(path: str | Path | None = None, overrides: list[str] | None = None) -> SSDConfig:
    raw: dict = {}
    if path is not None:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    raw.setdefault("task", "ssd")
    for ov in overrides or []:
        key, sep, value = ov.partition("=")
        if not sep or "." not in key:
            raise ValueError(f"override must look like section.key=value, got {ov!r}")
        section, k = key.split(".", 1)
        raw.setdefault(section, {})[k] = _coerce(value)
    return ssd_config_from_dict(raw)


def is_ssd_config(path: str | Path) -> bool:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return raw.get("task") == "ssd"
