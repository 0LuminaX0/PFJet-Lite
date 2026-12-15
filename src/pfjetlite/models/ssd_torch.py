"""Jet-SSD / PFJet-SSD detector (arXiv:2105.05785, arXiv:2202.04499), reimplemented in PyTorch.

Written from the papers and the structure of github.com/AdrianAlan/PF-Jet-SSD (that repository has no licence, so no
code is copied).

Layout (input 3 x 340 x 360, eta x phi; widths w[0..10]):

    backbone   stem 3->w0 (3x3 conv, BN, DropBlock, act), pool, dw w0->w1, dw w1->w2, dw w2->w3, pool,
               dw w3->w4, dw w4->w5, dw w5->w6, pool, dw w6->w7, dw w7->w8          -> grid 1: 44 x 46 (stride 8)
    neck1      L2Norm (learned per-channel scale) then an ECA gate
    head1      three bias-free 3x3 convs: 2 centre offsets, n_classes scores, 1 pT
    aux        pool, dw w8->w9, dw w9->w10, neck2, head2                           -> grid 2: 23 x 24, training only

`dw` = depthwise 3x3 conv + BN + act, then pointwise 1x1 conv + BN + act. Pools are 2x2 average pools with stride 2 and
padding 1 (zeros counted), which turn 340 x 360 into 171 x 181, 86 x 91, 44 x 46 and 23 x 24. The inference network is
backbone + neck1 + head1 (`inference_modules`); `aux` exists only to train it and stays float.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Widths of the released code (net-config.yml) and of PFJet-SSD's pruned network (net-config-last.yml).
WIDTHS_J = (32, 64, 128, 128, 256, 512, 512, 512, 512, 1024, 1024)
WIDTHS_P = (29, 55, 88, 85, 128, 128, 128, 128, 128, 128, 128)
INPUT_SHAPE = (3, 340, 360)


def activation(kind: str, channels: int) -> nn.Module:
    if kind == "prelu":
        return nn.PReLU(channels)
    if kind == "relu":
        return nn.ReLU()
    raise ValueError(f"activation must be prelu or relu, got {kind!r}")


class DropBlock2d(nn.Module):
    """DropBlock (arXiv:1810.12890) as in the `dropblock` package's DropBlock2D: one block mask per sample, shared by
    all channels, seeds drawn with probability p / block_size^2, output rescaled by the kept fraction. Identity in
    eval mode or with p = 0."""

    def __init__(self, p: float = 0.1, block_size: int = 3):
        super().__init__()
        if not 0.0 <= p < 1.0 or block_size % 2 == 0:
            raise ValueError("DropBlock needs 0 <= p < 1 and an odd block size")
        self.p, self.block_size = float(p), int(block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        gamma = self.p / self.block_size**2
        seeds = (torch.rand(x.shape[0], *x.shape[2:], device=x.device) < gamma).to(x.dtype)
        dropped = F.max_pool2d(seeds[:, None], self.block_size, stride=1, padding=self.block_size // 2)[:, 0]
        keep = 1.0 - dropped
        return x * keep[:, None] * (keep.numel() / keep.sum().clamp_min(1.0))


class L2Norm(nn.Module):
    """x / ||x||_2 over channels, times a learned per-channel scale (initialised to `scale`), as in SSD."""

    def __init__(self, channels: int, scale: float = 20.0, eps: float = 1e-10):
        super().__init__()
        self.weight = nn.Parameter(torch.full((channels,), float(scale)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).sum(1, keepdim=True).sqrt() + self.eps
        return x / norm * self.weight[None, :, None, None]


class ECA(nn.Module):
    """Efficient channel attention (arXiv:1910.03151): global average pool, a 1-D conv (k = 3) across channels,
    sigmoid, then the input scaled per channel."""

    def __init__(self, k: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.mean((2, 3))[:, None]  # (B, 1, C)
        a = torch.sigmoid(self.conv(a))[:, 0]  # (B, C)
        return x * a[:, :, None, None]


def conv_bn(cin: int, cout: int, act: str, dropblock: float) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         DropBlock2d(dropblock, 3), activation(act, cout))


def conv_dw(cin: int, cout: int, act: str) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False), nn.BatchNorm2d(cin),
                         activation(act, cin),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), activation(act, cout))


def pool() -> nn.AvgPool2d:
    return nn.AvgPool2d(2, stride=2, padding=1)


class Neck(nn.Sequential):
    def __init__(self, channels: int, l2norm: bool, attention: bool):
        super().__init__(*([L2Norm(channels)] if l2norm else []), *([ECA()] if attention else []))


class Head(nn.Module):
    """Per grid cell: 2 centre offsets, n_classes scores, 1 pT. Outputs (B, H*W, k), cells in row-major order."""

    def __init__(self, channels: int, n_classes: int):
        super().__init__()
        self.loc = nn.Conv2d(channels, 2, 3, padding=1, bias=False)
        self.cls = nn.Conv2d(channels, n_classes, 3, padding=1, bias=False)
        self.reg = nn.Conv2d(channels, 1, 3, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def flat(t):
            return t.permute(0, 2, 3, 1).reshape(t.shape[0], -1, t.shape[1])

        return flat(self.loc(x)), flat(self.cls(x)), flat(self.reg(x))


class JetSSD(nn.Module):
    def __init__(self, widths=WIDTHS_J, in_channels: int = 3, n_classes: int = 4, act: str = "prelu",
                 l2norm: bool = True, attention: bool = True, dropblock: float = 0.1, aux: bool = True):
        super().__init__()
        w = list(widths)
        if len(w) != 11:
            raise ValueError(f"JetSSD needs 11 widths, got {len(w)}")
        self.widths, self.n_classes = tuple(w), n_classes
        self.backbone = nn.Sequential(
            conv_bn(in_channels, w[0], act, dropblock), pool(),
            conv_dw(w[0], w[1], act), conv_dw(w[1], w[2], act), conv_dw(w[2], w[3], act), pool(),
            conv_dw(w[3], w[4], act), conv_dw(w[4], w[5], act), conv_dw(w[5], w[6], act), pool(),
            conv_dw(w[6], w[7], act), conv_dw(w[7], w[8], act),
        )
        self.neck1 = Neck(w[8], l2norm, attention)
        self.head1 = Head(w[8], n_classes)
        self.aux = nn.ModuleDict({
            "body": nn.Sequential(pool(), conv_dw(w[8], w[9], act), conv_dw(w[9], w[10], act)),
            "neck": Neck(w[10], l2norm, attention),
            "head": Head(w[10], n_classes),
        }) if aux else None

    def inference_modules(self) -> dict[str, nn.Module]:
        """The modules that exist at inference (everything else is training-only and stays float)."""
        return {"backbone": self.backbone, "neck1": self.neck1, "head1": self.head1}

    def forward(self, x: torch.Tensor, with_aux: bool | None = None):
        """(loc, cls, reg) for grid 1, with grid 2's cells appended when `with_aux` (default: in training mode)."""
        f1 = self.backbone(x)
        out = self.head1(self.neck1(f1))
        if with_aux is None:
            with_aux = self.training
        if with_aux and self.aux is not None:
            f2 = self.aux["body"](f1)
            out2 = self.aux["head"](self.aux["neck"](f2))
            out = tuple(torch.cat([a, b], 1) for a, b in zip(out, out2))
        return out


def inference_parameters(model: JetSSD) -> int:
    return sum(p.numel() for m in model.inference_modules().values() for p in m.parameters())


@torch.no_grad()
def count_ops_pfjet(model: JetSSD, input_shape=INPUT_SHAPE) -> int:
    """Operations of the inference network, counted as PF-Jet-SSD's `GetResources` does: a convolution costs
    out.numel() * in_channels / groups * kh * kw (multiply-accumulates), BatchNorm 2 * in.numel(), PReLU in.numel(),
    pooling and every other module 0; batch size 1."""
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            total += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        elif isinstance(m, nn.BatchNorm2d):
            total += 2 * inp[0].numel()
        elif isinstance(m, nn.PReLU):
            total += inp[0].numel()

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.PReLU))]
    was = model.training
    model.eval()
    try:
        model(torch.zeros(1, *input_shape, device=next(model.parameters()).device), with_aux=False)
    finally:
        model.train(was)
        for h in handles:
            h.remove()
    return total
