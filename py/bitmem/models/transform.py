"""The transform model, an alternative to the main model (rebuild.py): it
computes the new state instead of editing the old one.

For every slot, the model computes a full new chunk: 16 new bits and an
`exists` decision (the keep gate). New bit j of a chunk is
sign(copy_gain * old bit j + correction_j), where the correction comes from a
network on [chunk; token; context; read]. With the initial copy_gain of 3,
the untrained model reproduces every bit; a bit changes only when the
correction outweighs the copy term. Rounding to ±1 at every step removes
small errors before they can accumulate.

Options:
- separate_bits: the new bits come from their own hidden layer, so their
  gradient does not reach the exists decision.
- isolate_bits: the bit network sees detached inputs, so its gradient trains
  only its own weights and reaches no shared part (use with separate_bits).
- identity_copy: the backward pass treats the copy of old bits as the identity.
- fixed_copy_grad: the gradient with respect to the old bits is that of
  tanh(copy_gain * old), without the correction, so training the correction
  does not change how gradients pass back through the memory. The forward
  pass is unchanged, and the correction keeps its own gradient.
"""
import torch

from ..config import B, D, H2
from ..ste import hard_gate, hard_sign
from .prototype import param
from .rebuild import Rebuild


class Transform(Rebuild):
    NEW = Rebuild.NEW + ("copy_gain", "W2b", "b2b", "Wbits", "bbits")
    BITS = ("copy_gain", "W2b", "b2b", "Wbits", "bbits")   # the bit network; --freeze-bits fixes them

    def __init__(self, append_bias=0.0, keep_bias=1.0, copy_gain=3.0, separate_bits=False,
                 identity_copy=False, isolate_bits=False, fixed_copy_grad=False):
        super().__init__(append_bias, -30.0, keep_bias, True)   # Wflip and bflip stay unused
        self.identity_copy = identity_copy
        self.isolate_bits = isolate_bits
        self.fixed_copy_grad = fixed_copy_grad
        self.separate_bits = separate_bits
        self.copy_gain = torch.nn.Parameter(torch.full((B,), float(copy_gain)))
        self.W2b = param(B + D + B + B, H2); self.b2b = param(H2)    # used with separate_bits
        self.Wbits = param(H2, B, scale=0.01)
        self.bbits = torch.nn.Parameter(torch.zeros(B))

    def rebuild(self, mem, alive, e, r):
        x, u = self.chunk_features(mem, alive, e, r)
        logit = self.bk + self.proto_keep_score(mem, e) + u @ self.wkeep
        self.keep_logit = logit.detach()      # for --full-append evict-low
        exists = hard_gate(logit)
        # new bits, computed for every live chunk
        xb = x.detach() if self.isolate_bits else x
        ub = torch.tanh(xb @ self.W2b + self.b2b) if self.separate_bits else u
        corr = ub @ self.Wbits + self.bbits
        if self.identity_copy:
            # forward: the same rounded bits; backward: the copy passes the
            # gradient through unchanged (factor 1 per step, as in a residual
            # connection), and the correction gets the gradient of tanh
            hard = torch.where(self.copy_gain * mem + corr > 0, 1.0, -1.0)
            t = torch.tanh(corr)
            new = hard.detach() + (mem - mem.detach()) + (t - t.detach())
        elif self.fixed_copy_grad:
            hard = torch.where(self.copy_gain * mem + corr > 0, 1.0, -1.0)
            a = torch.tanh(self.copy_gain * mem)                  # the memory path, as with frozen bits
            b = torch.tanh(self.copy_gain * mem.detach() + corr)  # the correction's path
            new = hard + (a - a.detach()) + (b - b.detach())
        else:
            new = hard_sign(self.copy_gain * mem + corr)
        lv = (alive.detach() > 0).float()[..., None]
        changed = ((new.detach() != mem.detach()).float() * lv * exists.detach()[..., None]).sum((1, 2))
        mem = lv * new + (1 - lv) * mem       # deleted slots keep their old bits
        return mem, alive * exists, changed
