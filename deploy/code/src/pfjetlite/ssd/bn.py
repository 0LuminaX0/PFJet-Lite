"""BatchNorm statistics that fit the network as it is evaluated.

During training, every BN's running mean and variance follow the batches as the network trains on them: with
DropBlock on, after the stem. In eval mode DropBlock is the identity, so the BN layers behind it see another
distribution than the one their statistics describe. The baseline P hardly notices (+0.001 val mAP), but the
hardware-friendly variants and the QAT folds do (up to 0.25 val mAP, and large epoch-to-epoch swings).

`recalibrate_bn` recomputes the statistics from scratch on fixed training batches, as the network runs in eval mode
(DropBlock off, every other layer in eval), with each BN in training mode and a cumulative average. Nothing else
changes: no parameter, no momentum, no training flag.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import nullcontext

import torch
import torch.nn as nn


def batchnorms(model: nn.Module) -> list[nn.modules.batchnorm._BatchNorm]:
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def recalibrate_bn(model: nn.Module, batches: Iterable, device, autocast: Callable | None = None) -> int:
    """Recompute every BN's running statistics on `batches` (tensors, or (x, ...) tuples). Returns the number of
    events used. `autocast`: a function returning the context of the forward passes (as in training). Refuses a
    compressed model: its folds hold their own statistics, and their lanes move in training mode, so the float model
    is recalibrated before conversion instead (pfjetlite.ssd.train.build_model)."""
    if any(hasattr(m, "bn_out") for m in model.modules()):
        raise ValueError("recalibrate_bn: compressed model (PQuantML folds); recalibrate the float init instead")
    bns = batchnorms(model)
    was_training = model.training
    momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over the batches
    model.eval()
    for bn in bns:
        bn.train()
    n = 0
    try:
        for batch in batches:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device, non_blocking=True)
            with autocast() if autocast is not None else nullcontext():
                model(x, with_aux=True) if hasattr(model, "aux") else model(x)
            n += len(x)
    finally:
        for bn, mo in zip(bns, momenta):
            bn.momentum = mo
        model.train(was_training)
    return n
