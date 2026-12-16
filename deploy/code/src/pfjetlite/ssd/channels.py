"""The channel export of a pruned SSD.

Structured PDP leaves a pruned channel in the network with exactly zero output (the fold zeroes its weights and its
deployed bias, and the depthwise fold that reads it takes the same mask: `pfjetlite.models.ssd_pq.fold_class`). Such a
channel is zero from the pointwise fold that makes it up to the next pointwise fold, which multiplies it by its
weights and adds nothing. `remove_dead_channels` builds the network without them, the same compressed (quantized)
network at smaller widths, and copies every tensor with the dead channels left out, so its outputs are the source
model's, bit for bit (tests/test_ssd_pq.py). Its parameter count and BOPs are what the pruned model costs.

A channel is removed only when it is dead in both folds: the producing fold's deployed weights and bias are 0, and the
depthwise fold after it has a deployed bias of 0 there. The last backbone fold is never pruned (it feeds the neck).
"""
from __future__ import annotations

import copy
from typing import Callable

import torch
import torch.nn as nn

from pfjetlite.models.ssd_pq import fold_class


def _blocks(model) -> list[tuple[int, list[tuple[int, nn.Module]]]]:
    """[(backbone index, [(index in block, fold)])] for every block of the backbone (stem first)."""
    out = []
    for idx, m in enumerate(model.backbone):
        if isinstance(m, nn.Sequential):
            out.append((idx, [(j, x) for j, x in enumerate(m) if isinstance(x, fold_class())]))
    return out


@torch.no_grad()
def _dead(producer, follower) -> torch.Tensor:
    """Boolean per output channel of `producer` (after final compression): zero output, also through `follower`."""
    w, b = producer._weight, producer._bias
    dead = (w.flatten(1).abs().amax(1) == 0) & (b == 0)
    if follower is not None:
        dead &= follower._bias == 0
    return dead


def kept_channels(model) -> dict[int, torch.Tensor]:
    """{width index: indices of the channels to keep} for every block whose output was pruned. `model` must be after
    final compression (its `_weight` and `_bias` are the deployed ones)."""
    blocks = _blocks(model)
    out = {}
    for j, (_, folds) in enumerate(blocks):
        producer = folds[-1][1]
        if not producer.enable_pruning:
            continue
        if not producer._final_compression_done:
            raise ValueError("kept_channels needs a model after apply_final_compression")
        follower = blocks[j + 1][1][0][1] if j + 1 < len(blocks) else None
        if follower is not None and follower.groups == 1:
            follower = None  # a pointwise reader: its input column is simply dropped
        dead = _dead(producer, follower)
        if bool(dead.all()):
            dead[0] = False  # a layer keeps at least one channel
        out[j] = torch.nonzero(~dead).flatten()
    return out


def _slices(model, kept: dict[int, torch.Tensor]) -> dict[str, tuple[torch.Tensor | None, torch.Tensor | None]]:
    """{module name: (index of its output channels, index of its weight's input channels)} in the backbone."""
    out = {}
    cur = None  # the channels kept at the current point of the backbone (None: all)
    for j, (idx, _) in enumerate(_blocks(model)):
        block = model.backbone[idx]
        for k, m in enumerate(block):
            name = f"backbone.{idx}.{k}"
            if isinstance(m, fold_class()):
                if m.groups > 1:  # depthwise: its channels are its input's
                    out[name] = (cur, None)
                else:
                    produced = kept.get(j) if k == max(i for i, x in enumerate(block) if isinstance(x, fold_class())) \
                        else None
                    out[name] = (produced, cur)
                    cur = produced
            else:
                out[name] = (cur, None)  # activations (PReLU slopes), DropBlock
    return out


def remove_dead_channels(model, build: Callable[[list[int]], nn.Module]) -> tuple[nn.Module, dict]:
    """The network of `model` without its dead channels, and a report. `build(widths)` returns a freshly compressed,
    unpruned model of the same configuration at `widths` (built at the input size, so its cost hooks are right).
    `model` is not changed (a copy gets the final compression if it has not had it yet)."""
    from pquant.core.torch.layers import apply_final_compression

    src = copy.deepcopy(model).eval()
    apply_final_compression(src)
    kept = kept_channels(src)
    widths = list(src.widths)
    for j, idx in kept.items():
        widths[j] = int(idx.numel())
    small = build(widths)
    slices = _slices(src, kept)
    old = src.state_dict()
    new = {}
    for key, ref in small.state_dict().items():
        t = old[key]
        if t.shape != ref.shape:
            prefix = max((p for p in slices if key.startswith(p + ".")), key=len, default=None)
            if prefix is None:
                raise ValueError(f"{key}: shape {tuple(t.shape)} -> {tuple(ref.shape)} outside the backbone")
            out_idx, in_idx = slices[prefix]
            for d in range(t.dim()):
                if t.shape[d] == ref.shape[d]:
                    continue
                idx = out_idx if d == 0 else in_idx if (d == 1 and key.endswith("._weight")) else None
                if idx is None:
                    raise ValueError(f"{key}: no channel index for dimension {d}")
                t = t.index_select(d, idx.to(t.device))
        if t.shape != ref.shape:
            raise ValueError(f"{key}: {tuple(t.shape)} after slicing, expected {tuple(ref.shape)}")
        new[key] = t.clone()
    small.load_state_dict(new)
    small.eval()
    removed = {j: int(src.widths[j]) - widths[j] for j in kept}
    return small, {"widths_before": list(src.widths), "widths": widths, "removed": removed}


def small_config(cfg, widths: list[int]):
    """The run's config for the exported network: its widths, and no pruning (nothing is masked any more)."""
    from .config import ssd_config_from_dict

    raw = cfg.to_dict()
    raw["model"]["widths"] = list(widths)
    raw["compress"].update(pruning=None, sparsity=0.0, pretraining_epochs=0, fine_tuning_epochs=0)
    return ssd_config_from_dict(raw)


def remove_dead_channels_of_run(model, cfg, device) -> tuple[nn.Module, object, dict]:
    """`remove_dead_channels` for a model of a run's config: (small model, its config, report with both costs)."""
    from .cost import cost_report
    from .train import build_model

    def build(widths):
        return build_model(small_config(cfg, widths), device, from_checkpoint=True, log=lambda s: None)

    small, report = remove_dead_channels(model, build)
    report["cost_before"] = cost_report(model)["total"]
    report["cost"] = cost_report(small)["total"]
    return small, small_config(cfg, report["widths"]), report


def export_small_checkpoint(src, dst, device="cpu") -> dict:
    """checkpoints/final.pt (or any compressed, pruned checkpoint) -> the same network without its dead channels, as
    a checkpoint that `load_ssd_checkpoint` and scripts/evaluate.py read like any other."""
    from .train import load_ssd_checkpoint, stage_state

    device = torch.device(device)
    model, cfg = load_ssd_checkpoint(src, device)
    if cfg.compress.pruning is None:
        raise ValueError(f"{src}: not a pruned run (compress.pruning is null)")
    small, small_cfg, report = remove_dead_channels_of_run(model, cfg, device)
    ck = torch.load(src, map_location="cpu", weights_only=False)
    keep = {k: ck[k] for k in ("epoch", "val", "final_compression") if k in ck}
    torch.save({**keep, "model": small.state_dict(), "config": small_cfg.to_dict(), "pq_stage": stage_state(small),
                "channels": report, "source": str(src)}, dst)
    return report
