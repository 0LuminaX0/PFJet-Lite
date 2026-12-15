"""The SSD training loss of PF-Jet-SSD, reimplemented.

    L = (L_loc + L_cls + L_reg) / N,  N = number of priors matched to a jet (over the batch)

* L_loc: smooth-L1 (beta 1) on the 2 coded centre offsets of matched priors.
* L_cls: `cls="sigmoid"` (PF-Jet-SSD) - binary cross-entropy with logits on every class score, against one-hot
  targets smoothed by alpha (t = onehot * (1 - alpha) + alpha / C), summed over classes; `cls="softmax"` - the
  cross-entropy of the softmax over the classes, against the same smoothed targets (the function the
  detector scores with). Either over the matched priors and the hardest background priors (`neg_pos` per match in
  the same image, ranked by that loss).
* L_reg: smooth-L1 on the pT target of matched priors.

It also returns `scored`, the priors the class term reads (matches and mined negatives), for distillation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .boxes import VARIANCE, match_batch


class MultiBoxLoss(torch.nn.Module):
    def __init__(self, priors: torch.Tensor, n_classes: int = 4, threshold: float = 0.5, neg_pos: int = 3,
                 label_smoothing: float = 0.1, variance: float = VARIANCE, weights=(1.0, 1.0, 1.0),
                 cls: str = "sigmoid"):
        super().__init__()
        self.register_buffer("priors", priors)
        self.n_classes, self.threshold, self.neg_pos = n_classes, threshold, neg_pos
        self.alpha, self.variance, self.weights = label_smoothing, variance, tuple(weights)
        if cls not in ("sigmoid", "softmax"):
            raise ValueError("cls must be sigmoid or softmax")
        self.cls = cls

    def targets(self, jets: torch.Tensor, n_priors: int):
        """jets: (B, J, 4) [class, u, v, pT], class < 0 = padding. Per prior: class, coded offset, pT."""
        return match_batch(jets.float(), self.priors[:n_priors], self.threshold, self.variance)

    def forward(self, loc: torch.Tensor, cls: torch.Tensor, reg: torch.Tensor, jets: torch.Tensor) -> dict:
        loc, cls, reg = loc.float(), cls.float(), reg.float()
        cls_t, loc_t, pt_t = self.targets(jets, loc.shape[1])
        pos = cls_t > 0
        n = pos.sum().clamp_min(1).float()
        l_loc = F.smooth_l1_loss(loc[pos], loc_t[pos], reduction="sum") / n
        l_reg = F.smooth_l1_loss(reg[..., 0][pos], pt_t[pos], reduction="sum") / n
        if self.cls == "softmax":
            per_prior = F.cross_entropy(cls.flatten(0, 1), cls_t.flatten(), reduction="none",
                                        label_smoothing=self.alpha).view(cls_t.shape)  # (B, P)
        else:
            target = F.one_hot(cls_t, self.n_classes).float() * (1 - self.alpha) + self.alpha / self.n_classes
            per_prior = F.binary_cross_entropy_with_logits(cls, target, reduction="none").sum(-1)  # (B, P)
        with torch.no_grad():  # hard-negative mining: the background priors with the largest loss
            rank_loss = per_prior.masked_fill(pos, -1.0)
            n_neg = (self.neg_pos * pos.sum(1, keepdim=True)).clamp(max=pos.shape[1] - 1)
            order = rank_loss.argsort(1, descending=True).argsort(1)
            neg = (order < n_neg) & ~pos
        l_cls = per_prior[pos | neg].sum() / n
        wl, wc, wr = self.weights
        total = wl * l_loc + wc * l_cls + wr * l_reg
        return {"loss": total, "loc": l_loc.detach(), "cls": l_cls.detach(), "reg": l_reg.detach(),
                "n_pos": pos.sum().detach(), "scored": pos | neg}
