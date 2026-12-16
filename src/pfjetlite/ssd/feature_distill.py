"""Training-only spatial attention transfer for Jet-SSD."""

import torch
import torch.nn.functional as F


def attention_map(features: torch.Tensor) -> torch.Tensor:
    """Channel-independent, L2-normalized spatial attention."""
    if features.ndim != 4:
        raise ValueError("Expected features with shape B,C,H,W")

    attention = features.float().square().mean(dim=1)
    return F.normalize(
        attention.flatten(1), p=2, dim=1, eps=1e-8
    )


def feature_distillation_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
) -> torch.Tensor:
    """Match spatial attention despite different channel widths."""
    if student.shape[0] != teacher.shape[0]:
        raise ValueError("Teacher and student batch sizes differ")

    if student.shape[2:] != teacher.shape[2:]:
        raise ValueError("Teacher and student spatial shapes differ")

    s = attention_map(student)
    t = attention_map(teacher.detach())

    return (s - t).square().sum(dim=1).mean()



def forward_with_features(model, x, **kwargs):
    """Capture backbone features during a single forward pass."""
    captured = []

    def capture(module, inputs, output):
        captured.append(output)

    handle = model.backbone.register_forward_hook(capture)

    try:
        outputs = model(x, **kwargs)
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError("Expected exactly one backbone output")

    return outputs, captured[0]
