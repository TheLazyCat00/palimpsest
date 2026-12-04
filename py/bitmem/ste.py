"""Straight-through estimators.

Each function makes a hard decision in the forward pass and, in the backward
pass, differentiates it as if it were the smooth function behind it.
"""
import torch


def hard_gate(logit):
    """Forward: 1 if logit > 0 else 0. Backward: gradient of sigmoid(logit)."""
    p = torch.sigmoid(logit)
    # (p - p.detach()) is exactly 0, so the forward value is exactly 0 or 1
    return (logit > 0).float() + (p - p.detach())


def hard_sign(logit):
    """Forward: +1 if logit > 0 else -1. Backward: gradient of tanh(logit)."""
    s = torch.tanh(logit)
    # (s - s.detach()) is exactly 0, so the forward value is exactly +1 or -1
    return torch.where(logit > 0, 1.0, -1.0) + (s - s.detach())

