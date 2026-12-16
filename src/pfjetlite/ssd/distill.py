"""Distillation of the jet SSD from a trained teacher.

PQuantML's `ModelDistiller` expects one logits tensor and a cross-entropy hard term; the SSD has three outputs and
the multibox loss, so the term is ours, with the library's convention for the class part:

    L_kd  = weight     * T^2 * sum_cells KL(softmax(t / T) || softmax(s / T))     over the cells the multibox loss scores
    L_box = box_weight * sum_{cells with 1 - p_t(background) > jet_threshold} smooth-L1(s_loc - t_loc) + (s_pT - t_pT)

both divided by N, the number of matched priors of the batch, as the multibox terms are (pfjetlite.ssd.loss), so one
weight of 1.0 puts them on the same scale. The softmax is the detector's score (detect.score, PF-Jet-SSD's `Detect`).
The teacher runs online in eval mode on the student's augmented batch, grid 1 only; the student's training-only
grid-2 cells (appended after grid 1) are not distilled. Teacher and student must read the same input scaling.

The class term reads the cells the multibox loss's class term reads (`scored`: the matched priors and the mined hard
negatives), not every cell: on every cell, 83% of the term came from cells the teacher calls background with
p > 0.99, where the 8-bit student is a little less sure than the float teacher; pushing it there spread its logits until
the head's 8-bit output lane saturated, and the QAT run diverged within 10 steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pfjetlite.ssd.feature_distill import (
    feature_distillation_loss,
    forward_with_features,
)


class SSDDistiller(nn.Module):
    def __init__(self, teacher: nn.Module, weight: float = 1.0, box_weight: float = 1.0, temperature: float = 2.0,
                 jet_threshold: float = 0.5, feature_weight: float = 0.0):
        super().__init__()
        self.teacher = teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.weight, self.box_weight = float(weight), float(box_weight)
        self.temperature, self.jet_threshold = float(temperature), float(jet_threshold)
        self.feature_weight = float(feature_weight)
        if not 0 <= self.feature_weight < float("inf"):
            raise ValueError("feature_weight must be finite and non-negative")

    def train(self, mode: bool = True):  # the teacher stays in eval mode (BN running statistics, no DropBlock)
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def teacher_outputs(self, x: torch.Tensor):
        return tuple(t.float() for t in self.teacher(x, with_aux=False))

    def forward(self, x: torch.Tensor, student: tuple, n_pos: torch.Tensor, scored: torch.Tensor | None = None,
                student_features: torch.Tensor | None = None) -> dict:
        """`student`: (loc, cls, reg) as the student returned them (grid 2 may be appended); `n_pos`: the multibox
        loss's matched priors; `scored`: its (B, priors) mask of the cells its class term reads, or None for every
        cell. Returns the total `kd` to add to the loss and its two parts (detached)."""
        if self.feature_weight > 0:
            if student_features is None:
                raise ValueError("Feature KD requires student features")
            with torch.no_grad():
                teacher_out, teacher_features = forward_with_features(
                    self.teacher, x, with_aux=False
                )
                t_loc, t_cls, t_reg = (t.float() for t in teacher_out)
        else:
            t_loc, t_cls, t_reg = self.teacher_outputs(x)
        n_cells = t_cls.shape[1]
        s_loc, s_cls, s_reg = (s[:, :n_cells].float() for s in student)
        n = n_pos.float().clamp_min(1.0)
        T = self.temperature
        log_s = F.log_softmax(s_cls / T, -1)
        p_t = F.softmax(t_cls / T, -1)
        kl = (p_t * (torch.log(p_t.clamp_min(1e-12)) - log_s)).sum(-1)  # (B, cells)
        kl = kl.sum() if scored is None else kl[scored[:, :n_cells]].sum()
        l_cls = T * T * kl / n
        jet = (1.0 - t_cls.softmax(-1)[..., 0]) > self.jet_threshold  # (B, cells), at T = 1: the detector's view
        l_box = (F.smooth_l1_loss(s_loc[jet], t_loc[jet], reduction="sum")
                 + F.smooth_l1_loss(s_reg[jet], t_reg[jet], reduction="sum")) / n
        kd = self.weight * l_cls + self.box_weight * l_box
        result = {
            "kd": kd,
            "kd_cls": l_cls.detach(),
            "kd_box": l_box.detach(),
            "kd_cells": jet.sum().detach(),
        }

        if self.feature_weight > 0:
            l_feature = feature_distillation_loss(
                student_features, teacher_features
            )
            result["kd"] = kd + self.feature_weight * l_feature
            result["kd_feature"] = l_feature.detach()

        return result
