"""Attention over memory slots, shared by all models."""
import torch


def attention_weights(score, alive):
    """Unnormalised attention weights over memory slots.

    score and alive share their last dimension, the slots. Each weight is the
    slot's alive flag times exp(score - m), where m is the highest score among
    live slots, so every live weight is at most 1 and the best live slot's
    weight is exactly 1. Deleted slots are clamped to 1 as well; their alive
    flag of 0 removes them from the forward pass, but the gradient with
    respect to the flag still reports how keeping them would have changed the
    result. Callers divide by the sum of the weights, clamped to at least 1:
    with live slots the sum is at least 1, and with none the result is 0.
    """
    live = alive.detach() > 0
    m = torch.where(live, score, torch.full_like(score, -1e9)).max(-1, keepdim=True).values
    m = torch.where(live.any(-1, keepdim=True), m, torch.zeros_like(m)).detach()
    return alive * torch.exp(torch.clamp(score - m, max=0.0))
