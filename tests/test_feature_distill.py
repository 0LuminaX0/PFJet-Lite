"""Spatial attention feature distillation (distill.feature_weight)."""

import pytest
import torch

from pfjetlite.models.ssd_torch import JetSSD
from pfjetlite.ssd.config import load_ssd_config, validate
from pfjetlite.ssd.distill import SSDDistiller
from pfjetlite.ssd.feature_distill import attention_map, feature_distillation_loss, forward_with_features


def test_attention_map_is_unit_norm_per_sample():
    a = attention_map(torch.randn(3, 5, 4, 6))
    assert a.shape == (3, 24)
    assert torch.allclose(a.norm(dim=1), torch.ones(3), atol=1e-6)


def test_loss_is_zero_for_equal_maps_and_accepts_different_widths():
    s = torch.randn(2, 4, 5, 5)
    assert feature_distillation_loss(s, s.clone()).item() == pytest.approx(0.0, abs=1e-7)
    t = torch.randn(2, 16, 5, 5)  # a wider teacher: only the spatial shape must match
    assert feature_distillation_loss(s, t).item() > 0
    with pytest.raises(ValueError):
        feature_distillation_loss(s, torch.randn(2, 4, 6, 5))


def test_loss_sends_no_gradient_to_the_teacher():
    s = torch.randn(2, 4, 5, 5, requires_grad=True)
    t = torch.randn(2, 8, 5, 5, requires_grad=True)
    feature_distillation_loss(s, t).backward()
    assert s.grad is not None and t.grad is None


def test_forward_with_features_returns_the_model_outputs_and_the_backbone_output():
    torch.manual_seed(0)
    m = JetSSD([8] * 11).eval()
    x = torch.randn(1, 3, 340, 360)
    with torch.no_grad():
        out, f = forward_with_features(m, x)
        ref = m(x)
        assert torch.equal(f, m.backbone(x))
    assert all(torch.equal(a, b) for a, b in zip(out, ref))


def test_feature_weight_zero_leaves_the_distillation_loss_unchanged():
    """The ablation's control (feature_weight 0) is the output distillation as before."""
    torch.manual_seed(0)
    teacher, student = JetSSD([8] * 11), JetSSD([4] * 11)
    student.train()
    x = torch.randn(2, 3, 340, 360)
    out, feats = forward_with_features(student, x)
    n_pos = torch.tensor(3.0)
    plain = SSDDistiller(teacher)(x, out, n_pos)
    zero = SSDDistiller(teacher, feature_weight=0.0)(x, out, n_pos)
    assert torch.equal(plain["kd"], zero["kd"]) and "kd_feature" not in zero
    on = SSDDistiller(teacher, feature_weight=1.0)(x, out, n_pos, student_features=feats)
    assert on["kd"].item() == pytest.approx((plain["kd"] + on["kd_feature"]).item(), rel=1e-5)
    with pytest.raises(ValueError):
        SSDDistiller(teacher, feature_weight=1.0)(x, out, n_pos)
    with pytest.raises(ValueError):
        SSDDistiller(teacher, feature_weight=-1.0)


def test_config_requires_a_teacher_for_feature_distillation():
    cfg = load_ssd_config("configs/smoke.yaml")
    cfg.distill.teacher, cfg.distill.feature_weight = None, 1.0
    with pytest.raises(ValueError):
        validate(cfg)
