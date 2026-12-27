"""The rebuild model, the main model: chunks attend over each other.
runs/py/main.sh holds its current recipe.

Each chunk attends over the live chunks, then a small network on
[chunk; token; context; read] adds to the prototype's keep score and decides
which of the chunk's bits to flip. A kept chunk becomes old XOR mask. The
flip biases start negative, so the untrained model copies every chunk
unchanged; --flip-bias -30 turns flips off for good.
"""
import torch

from ..attention import attention_weights
from ..config import B, D, H2
from ..ste import hard_gate
from .prototype import Prototype, param


class Rebuild(Prototype):
    NEW = ("Wcq", "W2", "b2", "wkeep", "Wflip", "bflip")   # parameters the prototype lacks

    def __init__(self, append_bias=0.0, flip_bias=-2.0, keep_bias=1.0, keep_context=True):
        super().__init__(append_bias, keep_bias)
        self.keep_context = keep_context
        self.Wcq = param(B + D, B)                   # chunk-to-chunk attention query
        self.W2 = param(B + D + B + B, H2); self.b2 = param(H2)
        # keep decision (bias self.bk = +1); near-zero weights, so the untrained
        # model keeps every chunk instead of deleting a random fifth each step
        self.wkeep = param(H2, scale=0.01)
        # near-zero flip weights: the untrained model copies every chunk exactly,
        # and the flip gates still receive a gradient through their sigmoid
        self.Wflip = param(H2, B, scale=0.01)
        self.bflip = torch.nn.Parameter(torch.full((B,), float(flip_bias)))

    def chunk_features(self, mem, alive, e, r):
        """Per-chunk input x = [chunk; token; context; read], [N,C,2B+D+B], and
        its hidden layer u = tanh(x W2 + b2), [N,C,H2]. Each chunk reads the
        live chunks (itself included) with its own query, with the same
        weighting as read(), computed as one batched matrix product."""
        n, c, _ = mem.shape
        ee = e[:, None, :].expand(n, c, D)
        q = torch.cat([mem, ee], -1) @ self.Wcq                          # [N,C,B]
        score = torch.bmm(q, mem.transpose(1, 2)) * 0.25                 # [N,C(query),C(key)]
        w = attention_weights(score, alive[:, None, :])
        ctx = torch.bmm(w, mem) / w.sum(-1, keepdim=True).clamp(min=1.0)  # [N,C,B]
        x = torch.cat([mem, ee, ctx, r[:, None, :].expand(n, c, B)], -1)
        return x, torch.tanh(x @ self.W2 + self.b2)

    def rebuild(self, mem, alive, e, r):
        _, u = self.chunk_features(mem, alive, e, r)
        # the prototype's keep score plus a context term whose weights start
        # near zero: the untrained model decides exactly like the prototype,
        # and training adds context
        ctx_term = u @ self.wkeep if self.keep_context else 0.0
        logit = self.bk + self.proto_keep_score(mem, e) + ctx_term      # [N,C]
        self.keep_logit = logit.detach()      # for --full-append evict-low
        keep = hard_gate(logit)
        live = (alive.detach() > 0).float()
        flip = hard_gate(u @ self.Wflip + self.bflip) * live[..., None]  # [N,C,B]
        mem = mem * (1 - 2 * flip)            # XOR in the ±1 encoding: flipping negates a bit
        flips = (flip * keep.detach()[..., None]).sum((1, 2))   # keeps the flip gradient
        return mem, alive * keep, flips
