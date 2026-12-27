"""The prototype model: the model of bitmem.c, trained with gradients. It is
the baseline and the base class of the main model (rebuild.py), which the
transform model extends in turn.

One step reads the memory, predicts, rebuilds the existing chunks and may
append one chunk. Every decision is hard in the forward pass; the backward
pass uses the straight-through estimator (see ste.py).

The memory is a fixed array of config.MAXC slots, each with an `alive` flag
(1 = the chunk is in memory). Deleting a chunk sets its flag to 0 and leaves
its bits in the slot, so the gradient can still report how keeping it would
have changed later reads (see attention.attention_weights). An append writes
into the free slot written longest ago, so a deleted chunk keeps supplying
that gradient for as long as possible. With --full-append evict, an append
into a full memory overwrites the live chunk written longest ago; with
--full-append evict-low, the live chunk with the lowest keep score.
"""
import torch
import torch.nn.functional as F

from .. import config
from ..attention import attention_weights
from ..config import B, D, H
from ..ste import hard_gate, hard_sign
from .. import task
from ..task import NV, is_noise


def param(*shape, scale=0.3):
    """A parameter drawn from a normal distribution with the given scale."""
    return torch.nn.Parameter(scale * torch.randn(*shape))


class Prototype(torch.nn.Module):
    NEW = ()    # parameters added by subclasses; train.py may give them their own learning rate
    BITS = ()   # parameters --freeze-bits fixes (the transform model's bit network)

    def __init__(self, append_bias=0.0, keep_bias=1.0):
        super().__init__()
        self.E = param(task.vocab_size(), D)   # token embeddings
        self.Wq = param(D, B)           # read query
        self.W1 = param(D + B, H); self.b1 = param(H)
        self.Wo = param(H, NV); self.bo = param(NV)
        self.Wk = param(D, B)           # keep/delete query
        self.bk = torch.nn.Parameter(torch.tensor(float(keep_bias)))   # +1: start by keeping everything
        self.Wa = param(D + B); self.ba = torch.nn.Parameter(torch.tensor(float(append_bias)))
        self.Wc = param(D + B, B); self.bc = param(B)

    def init_state(self, n, device):
        c = config.MAXC
        return dict(mem=torch.zeros(n, c, B, device=device),
                    alive=torch.zeros(n, c, device=device),
                    wtime=torch.zeros(n, c, device=device))

    def read(self, mem, alive, query):
        """Attention over live chunks. query: [N,B]. Returns the attention-
        weighted sum of the live chunks' ±1 vectors, [N,B]."""
        score = torch.einsum("...cb,...b->...c", mem, query) * 0.25
        w = attention_weights(score, alive)
        return torch.einsum("...c,...cb->...b", w, mem) / w.sum(-1, keepdim=True).clamp(min=1.0)

    def proto_keep_score(self, mem, e):
        """Keep score from a chunk's own bits and the token, without the bias."""
        return torch.einsum("ncb,nb->nc", mem, e @ self.Wk)

    def rebuild(self, mem, alive, e, r):
        """Keep or delete each chunk on its own bits and the token. Returns the
        new mem, the new alive flags and the number of changed bits per row."""
        logit = self.bk + self.proto_keep_score(mem, e)
        self.keep_logit = logit.detach()
        keep = hard_gate(logit)
        return mem, alive * keep, torch.zeros(mem.shape[0], device=mem.device)

    def step(self, st, x, t):
        """One step for a batch. x: [N] token ids. Returns logits [N,NV], the new
        state, the append gate [N] and the changed bits per row [N]."""
        mem, alive = st["mem"], st["alive"]
        e = self.E[x]                                          # [N,D]

        # 1. READ
        r = self.read(mem, alive, e @ self.Wq)                 # [N,B]

        # 2. PREDICT
        inp = torch.cat([e, r], 1)                             # [N,D+B]
        h = torch.tanh(inp @ self.W1 + self.b1)
        logits = h @ self.Wo + self.bo

        # 3. REBUILD the existing chunks
        mem, alive, changed = self.rebuild(mem, alive, e, r)

        # 4. APPEND into the free slot written longest ago. In a full memory,
        # config.FULL_APPEND decides: "drop" writes nothing; "evict" overwrites
        # the live chunk written longest ago, "evict-low" the live chunk with
        # the lowest keep score of this step's rebuild (self.keep_logit), if
        # the append gate is open.
        g = hard_gate(inp @ self.Wa + self.ba)                 # [N]
        bits = hard_sign(inp @ self.Wc + self.bc)              # [N,B]
        free = alive.detach() == 0
        has_free = free.any(1, keepdim=True).float()           # [N,1]
        slot = torch.where(free, st["wtime"], torch.full_like(st["wtime"], 1e9)).argmin(1)
        if config.FULL_APPEND in ("evict", "evict-low"):
            victim = st["wtime"].argmin(1) if config.FULL_APPEND == "evict" else self.keep_logit.argmin(1)
            slot = torch.where(has_free[:, 0] > 0, slot, victim)
            onehot = F.one_hot(slot, config.MAXC).float()
        else:
            onehot = F.one_hot(slot, config.MAXC).float() * has_free
        free_hot = onehot * has_free                           # free slot, written whatever g is
        write = free_hot + (onehot - free_hot) * g[:, None]    # evicted slot, written only if g = 1
        mem = mem * (1 - write[..., None]) + write[..., None] * bits[:, None, :]
        alive = alive * (1 - free_hot) + free_hot * g[:, None]
        wtime = torch.where(write > 0, torch.full_like(st["wtime"], float(t)), st["wtime"])
        appended = g * onehot.sum(1)
        return logits, dict(mem=mem, alive=alive, wtime=wtime), appended, changed

    def run(self, tok, tgt, valid):
        """Run a padded batch. Returns summed log p over GETs, GET count, correct
        count, summed memory size and summed appends (both with gradients),
        and a dict of statistics; stats["flip_sum"] is the summed number of
        changed bits, with its gradient. Everything stays on the device until
        the end, so a GPU never waits for the CPU within a batch."""
        n, T = tok.shape
        st = self.init_state(n, tok.device)
        z = lambda: torch.zeros((), device=tok.device)
        logp_sum, mem_sum, app_sum, flip_sum = z(), z(), z(), z()
        ngets, correct, noise_steps, noise_app, capped = z(), z(), z(), z(), z()
        memmax = z()
        for t in range(T):
            logits, st, appended, fl = self.step(st, tok[:, t], t)
            v = valid[:, t]
            q = ((tgt[:, t] >= 0) & (v > 0)).float()           # 1 for scored GET tokens
            y = tgt[:, t].clamp(min=0)
            lp = F.log_softmax(logits, 1).gather(1, y[:, None])[:, 0]
            logp_sum = logp_sum + (lp * q).sum()
            ngets = ngets + q.sum()
            correct = correct + ((logits.argmax(1) == y).float() * q).sum()
            size = st["alive"].sum(1)
            mem_sum = mem_sum + (size * v).sum()
            app_sum = app_sum + (appended * v).sum()
            flip_sum = flip_sum + (fl * v).sum()
            with torch.no_grad():
                noise = is_noise(tok[:, t]).float() * v
                noise_steps = noise_steps + noise.sum()
                noise_app = noise_app + (appended.detach() * noise).sum()
                capped = capped + ((size.detach() >= config.MAXC).float() * v).sum()
                memmax = torch.maximum(memmax, (size.detach() * v).max())
        stats = dict(noise_steps=float(noise_steps), noise_app=float(noise_app),
                     capped=float(capped), memmax=int(memmax), flips=float(flip_sum.detach()),
                     flip_sum=flip_sum)
        return logp_sum, int(ngets), int(correct), mem_sum, app_sum, stats
