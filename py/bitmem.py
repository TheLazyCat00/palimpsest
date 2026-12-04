"""bitmem prototype trained with gradients (PyTorch).

The model and the key-value task match bitmem.c: one token per step, a memory
of 16-bit chunks, keep/delete decisions per chunk and at most one append per
step. Every decision is hard in the forward pass. The backward pass uses the
straight-through estimator: it differentiates each hard decision as if it
were the probability behind it.

The memory is a fixed array of MAXC slots, each with an `alive` flag (1 = the
chunk is in memory). Deleting a chunk sets its flag to 0 and leaves its bits
in the slot. Reads weight each slot by its flag, so a deleted chunk changes
nothing in the forward pass, but the gradient of the read with respect to
the flag still reports how keeping the chunk would have changed the
prediction. An append writes into the free slot that was written longest
ago, so a deleted chunk keeps supplying that gradient for as long as possible.

Run: python py/bitmem.py --help
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

# ---- task (same as bitmem.c) ----
K, NV, NNOISE = 4, 4, 4
V = K * NV + K + NNOISE


def tok_set(k, v): return k * NV + v
def tok_get(k): return K * NV + k
def tok_noise(i): return K * NV + K + i


def is_noise(tok): return tok >= K * NV + K


def gen_episode(rng, length, mode):
    """Return (tokens, targets); target is the value for GET tokens, else -1.

    mode 0: mixed stream of `length` tokens.
    mode 1: 2K sets (all keys, then overwrites), `length` noise tokens, K gets.
    """
    tok, tgt = [], []
    val = [0] * K
    isset = [False] * K
    if mode == 0:
        for _ in range(length):
            u = rng.random()
            if u < 0.15:
                k, v = rng.integers(K), rng.integers(NV)
                val[k], isset[k] = v, True
                tok.append(tok_set(k, v)); tgt.append(-1)
            elif u < 0.30 and any(isset):
                k = rng.choice([i for i in range(K) if isset[i]])
                tok.append(tok_get(k)); tgt.append(val[k])
            else:
                tok.append(tok_noise(rng.integers(NNOISE))); tgt.append(-1)
    else:
        for i in range(2 * K):
            k = i if i < K else rng.integers(K)
            v = rng.integers(NV)
            val[k] = v
            tok.append(tok_set(k, v)); tgt.append(-1)
        for _ in range(length):
            tok.append(tok_noise(rng.integers(NNOISE))); tgt.append(-1)
        for k in range(K):
            tok.append(tok_get(k)); tgt.append(val[k])
    return tok, tgt


def make_batch(episodes, device):
    """Pad episodes to one length. Returns tok [N,T], tgt [N,T], valid [N,T]."""
    n, t = len(episodes), max(len(e[0]) for e in episodes)
    tok = np.full((n, t), tok_noise(0), dtype=np.int64)
    tgt = np.full((n, t), -1, dtype=np.int64)
    valid = np.zeros((n, t), dtype=np.float32)
    for i, (et, eg) in enumerate(episodes):
        tok[i, :len(et)] = et
        tgt[i, :len(eg)] = eg
        valid[i, :len(et)] = 1
    return (torch.from_numpy(tok).to(device), torch.from_numpy(tgt).to(device),
            torch.from_numpy(valid).to(device))


# ---- straight-through estimators ----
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


# ---- model ----
D, B, H = 16, 16, 32
MAXC = 64            # memory slots; main() sets it from --maxc


class BitMem(torch.nn.Module):
    def __init__(self, append_bias=0.0, keep_bias=1.0):
        super().__init__()
        r = lambda *shape: torch.nn.Parameter(0.3 * torch.randn(*shape))
        self.E = r(V, D)            # token embeddings
        self.Wq = r(D, B)           # read query
        self.W1 = r(D + B, H); self.b1 = r(H)
        self.Wo = r(H, NV); self.bo = r(NV)
        self.Wk = r(D, B)           # keep/delete query
        self.bk = torch.nn.Parameter(torch.tensor(float(keep_bias)))   # start by keeping everything
        self.Wa = r(D + B); self.ba = torch.nn.Parameter(torch.tensor(float(append_bias)))
        self.Wc = r(D + B, B); self.bc = r(B)

    def init_state(self, n, device):
        return dict(mem=torch.zeros(n, MAXC, B, device=device),
                    alive=torch.zeros(n, MAXC, device=device),
                    wtime=torch.zeros(n, MAXC, device=device))

    def read(self, mem, alive, query):
        """Attention over live chunks. query: [..., B] per row of mem [..., C, B].
        Returns the attention-weighted sum of the live chunks' ±1 vectors."""
        score = torch.einsum("...cb,...b->...c", mem, query) * 0.25
        live = alive.detach() > 0
        m = torch.where(live, score, torch.full_like(score, -1e9)).max(-1, keepdim=True).values
        m = torch.where(live.any(-1, keepdim=True), m, torch.zeros_like(m)).detach()
        # m is the highest score among live chunks, so every live factor is
        # at most 1 and the best live chunk's factor is exactly 1. Deleted
        # chunks are clamped to 1 as well; they only matter for the gradient.
        w = alive * torch.exp(torch.clamp(score - m, max=0.0))
        # with live chunks the sum is at least 1; with none, the read is 0
        return torch.einsum("...c,...cb->...b", w, mem) / w.sum(-1, keepdim=True).clamp(min=1.0)

    def rebuild(self, mem, alive, e, r):
        """KEEP / DELETE: each chunk is judged on its own bits and the token.
        Returns the new mem, the new alive flags and the number of flipped bits."""
        kq = e @ self.Wk
        keep = hard_gate(self.bk + torch.einsum("ncb,nb->nc", mem, kq))
        return mem, alive * keep, torch.zeros(mem.shape[0], device=mem.device)

    def step(self, st, x, t):
        """One step for a batch. x: [N] token ids. Returns logits [N,NV], the new
        state, the append gate [N] and the flipped bits per row [N]."""
        mem, alive = st["mem"], st["alive"]
        e = self.E[x]                                          # [N,D]

        # 1. READ
        r = self.read(mem, alive, e @ self.Wq)                 # [N,B]

        # 2. PREDICT
        inp = torch.cat([e, r], 1)                             # [N,D+B]
        h = torch.tanh(inp @ self.W1 + self.b1)
        logits = h @ self.Wo + self.bo

        # 3. REBUILD the existing chunks
        mem, alive, flips = self.rebuild(mem, alive, e, r)

        # 4. APPEND into the free slot written longest ago
        g = hard_gate(inp @ self.Wa + self.ba)                 # [N]
        bits = hard_sign(inp @ self.Wc + self.bc)              # [N,B]
        free = alive.detach() == 0
        slot = torch.where(free, st["wtime"], torch.full_like(st["wtime"], 1e9)).argmin(1)
        onehot = F.one_hot(slot, MAXC).float() * free.any(1, keepdim=True).float()
        mem = mem * (1 - onehot[..., None]) + onehot[..., None] * bits[:, None, :]
        alive = alive * (1 - onehot) + onehot * g[:, None]
        wtime = torch.where(onehot > 0, torch.full_like(st["wtime"], float(t)), st["wtime"])
        appended = g * onehot.sum(1)
        return logits, dict(mem=mem, alive=alive, wtime=wtime), appended, flips


    def run(self, tok, tgt, valid):
        """Run a padded batch. Returns summed log p over GETs, GET count, correct
        count, summed memory size, summed appends (these two keep their
        gradients) and a dict of statistics; stats["flip_sum"] is the summed
        number of flipped bits, with its gradient. Everything stays on the device
        until the end, so a GPU never waits for the CPU within a batch."""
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
                capped = capped + ((size.detach() >= MAXC).float() * v).sum()
                memmax = torch.maximum(memmax, (size.detach() * v).max())
        stats = dict(noise_steps=float(noise_steps), noise_app=float(noise_app),
                     capped=float(capped), memmax=int(memmax), flips=float(flip_sum.detach()),
                     flip_sum=flip_sum)
        return logp_sum, int(ngets), int(correct), mem_sum, app_sum, stats


class BitMemRebuild(BitMem):
    """The rebuild stage from DESIGN.md. Each chunk attends over the live
    chunks, then a small network on [chunk; token; context; read] adds to the
    prototype's keep score and decides which of the chunk's bits to flip. A kept chunk becomes
    old XOR mask; the flip biases start negative, so the initial model copies
    every chunk unchanged."""

    NEW = ("Wcq", "W2", "b2", "wkeep", "Wflip", "bflip")   # parameters the prototype lacks

    def __init__(self, append_bias=0.0, flip_bias=-2.0, keep_bias=1.0, keep_context=True):
        super().__init__(append_bias, keep_bias)
        self.keep_context = keep_context
        r = lambda *shape: torch.nn.Parameter(0.3 * torch.randn(*shape))
        H2 = 32
        self.Wcq = r(B + D, B)                   # chunk-to-chunk attention query
        self.W2 = r(B + D + B + B, H2); self.b2 = r(H2)
        # keep decision (bias self.bk = +1); near-zero weights, so the untrained
        # model keeps every chunk instead of deleting a random fifth each step
        self.wkeep = torch.nn.Parameter(0.01 * torch.randn(H2))
        # near-zero flip weights: the untrained model copies every chunk exactly,
        # and the flip gates still receive a gradient through their sigmoid
        self.Wflip = torch.nn.Parameter(0.01 * torch.randn(H2, B))
        self.bflip = torch.nn.Parameter(torch.full((B,), float(flip_bias)))

    def rebuild(self, mem, alive, e, r):
        n, c, _ = mem.shape
        ee = e[:, None, :].expand(n, c, D)
        # each chunk reads the live chunks (itself included) with its own query;
        # same weighting as read(), computed as one batched matrix product
        q = torch.cat([mem, ee], -1) @ self.Wcq                          # [N,C,B]
        score = torch.bmm(q, mem.transpose(1, 2)) * 0.25                 # [N,C(query),C(key)]
        live = (alive.detach() > 0)[:, None, :]
        m = torch.where(live, score, torch.full_like(score, -1e9)).max(-1, keepdim=True).values
        m = torch.where(live.any(-1, keepdim=True), m, torch.zeros_like(m)).detach()
        w = alive[:, None, :] * torch.exp(torch.clamp(score - m, max=0.0))
        ctx = torch.bmm(w, mem) / w.sum(-1, keepdim=True).clamp(min=1.0)  # [N,C,B]
        u = torch.tanh(torch.cat([mem, ee, ctx, r[:, None, :].expand(n, c, B)], -1) @ self.W2 + self.b2)
        # the prototype's keep score (chunk bits against a token query) plus a
        # context term whose weights start near zero: the untrained model
        # decides exactly like the prototype, and training adds context
        proto = torch.einsum("ncb,nb->nc", mem, e @ self.Wk)
        ctx_term = u @ self.wkeep if self.keep_context else 0.0
        keep = hard_gate(self.bk + proto + ctx_term)                     # [N,C]
        live = (alive.detach() > 0).float()
        flip = hard_gate(u @ self.Wflip + self.bflip) * live[..., None]  # [N,C,B]
        mem = mem * (1 - 2 * flip)            # XOR in the ±1 encoding: flipping negates a bit
        flips = (flip * keep.detach()[..., None]).sum((1, 2))   # keeps the flip gradient
        return mem, alive * keep, flips


class BitMemTransform(BitMemRebuild):
    """Transforms the state instead of editing it. For every slot, the model
    computes a full new chunk: 16 new bits and an `exists` decision (the keep
    gate). New bit j of a chunk is sign(copy_gain * old bit j + correction_j),
    where the correction comes from a network on [chunk; token; context;
    read]. With the initial copy_gain of 3, the untrained model reproduces
    every bit; a bit changes only when the correction outweighs the copy
    term. Rounding to ±1 at every step removes small errors before they can
    accumulate. With separate_bits, the new bits come from their own hidden
    layer, so their gradient does not reach the exists decision."""

    NEW = BitMemRebuild.NEW + ("copy_gain", "W2b", "b2b", "Wbits", "bbits")

    def __init__(self, append_bias=0.0, keep_bias=1.0, copy_gain=3.0, separate_bits=False,
                 identity_copy=False, isolate_bits=False):
        super().__init__(append_bias, -30.0, keep_bias, True)
        self.identity_copy = identity_copy
        self.isolate_bits = isolate_bits
        r = lambda *shape: torch.nn.Parameter(0.3 * torch.randn(*shape))
        H2 = 32
        self.separate_bits = separate_bits
        self.copy_gain = torch.nn.Parameter(torch.full((B,), float(copy_gain)))
        self.W2b = r(B + D + B + B, H2); self.b2b = r(H2)    # used with separate_bits
        self.Wbits = torch.nn.Parameter(0.01 * torch.randn(H2, B))
        self.bbits = torch.nn.Parameter(torch.zeros(B))

    def rebuild(self, mem, alive, e, r):
        n, c, _ = mem.shape
        ee = e[:, None, :].expand(n, c, D)
        q = torch.cat([mem, ee], -1) @ self.Wcq
        score = torch.bmm(q, mem.transpose(1, 2)) * 0.25
        live = (alive.detach() > 0)[:, None, :]
        m = torch.where(live, score, torch.full_like(score, -1e9)).max(-1, keepdim=True).values
        m = torch.where(live.any(-1, keepdim=True), m, torch.zeros_like(m)).detach()
        w = alive[:, None, :] * torch.exp(torch.clamp(score - m, max=0.0))
        ctx = torch.bmm(w, mem) / w.sum(-1, keepdim=True).clamp(min=1.0)
        x = torch.cat([mem, ee, ctx, r[:, None, :].expand(n, c, B)], -1)
        u = torch.tanh(x @ self.W2 + self.b2)
        # exists: the prototype's keep score plus the context term
        proto = torch.einsum("ncb,nb->nc", mem, e @ self.Wk)
        exists = hard_gate(self.bk + proto + u @ self.wkeep)
        # new bits, computed for every live chunk
        # with isolate_bits the bit network sees detached inputs, so its
        # gradient trains only its own weights and reaches no shared part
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
        else:
            new = hard_sign(self.copy_gain * mem + corr)
        lv = (alive.detach() > 0).float()[..., None]
        changed = ((new.detach() != mem.detach()).float() * lv * exists.detach()[..., None]).sum((1, 2))
        mem = lv * new + (1 - lv) * mem       # deleted slots keep their old bits
        return mem, alive * exists, changed


# ---- evaluation ----
@torch.no_grad()
def evaluate(model, name, mode, length, neps, seed, device):
    rng = np.random.default_rng(seed)
    tok, tgt, valid = make_batch([gen_episode(rng, length, mode) for _ in range(neps)], device)
    logp, ngets, correct, mem_sum, app_sum, s = model.run(tok, tgt, valid)
    steps = float(valid.sum())
    res = dict(acc=100.0 * correct / max(ngets, 1), mem=float(mem_sum) / steps, max=s["memmax"],
               noise_app=s["noise_app"] / max(s["noise_steps"], 1), app=float(app_sum) / steps,
               cap=s["capped"] / steps, flips=s["flips"] / steps)
    print(f"  {name:12s} len={length:7d}  acc={res['acc']:6.2f}%  mem avg={res['mem']:5.2f} "
          f"max={res['max']:2d}  append/noise={res['noise_app']:.3f}  append/step={res['app']:.3f}  "
          f"at-cap={res['cap']:.3f}  flips/step={res['flips']:.2f}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=2000, help="training updates")
    ap.add_argument("--batch", type=int, default=256, help="episodes per update")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lambda-max", type=float, default=0.005, help="cost per chunk held, per step")
    ap.add_argument("--alpha-max", type=float, default=0.0, help="cost per append, per step")
    ap.add_argument("--lstart", type=float, default=0.5, help="fraction of training where the costs start ramping")
    ap.add_argument("--lfull", type=float, default=0.75, help="fraction of training where the costs reach their max")
    ap.add_argument("--gapmax", type=int, default=30, help="longest noise gap in long-gap training episodes")
    ap.add_argument("--mixmax", type=int, default=80, help="mixed training episodes have 20 to mixmax-1 tokens")
    ap.add_argument("--maxc", type=int, default=64, help="memory slots (the largest possible memory)")
    ap.add_argument("--append-bias", type=float, default=0.0, help="initial append gate bias")
    ap.add_argument("--model", choices=["prototype", "rebuild", "transform"], default="prototype",
                    help="prototype: per-chunk keep/delete; rebuild: chunks attend to each other, keep/delete and flip bits")
    ap.add_argument("--flip-bias", type=float, default=-2.0, help="initial flip bias (rebuild model)")
    ap.add_argument("--keep-bias", type=float, default=1.0, help="initial keep bias")
    ap.add_argument("--copy-gain", type=float, default=3.0, help="transform model: initial weight of the old bit")
    ap.add_argument("--separate-bits", action="store_true", help="transform model: own hidden layer for the new bits")
    ap.add_argument("--freeze-bits", action="store_true",
                    help="transform model: never train the bit correction (sanity check: then it copies like the rebuild model)")
    ap.add_argument("--isolate-bits", action="store_true",
                    help="transform model: the bit network's inputs are detached (use with --separate-bits)")
    ap.add_argument("--identity-copy", action="store_true",
                    help="transform model: the backward pass treats the copy of old bits as the identity")
    ap.add_argument("--flip-cost", type=float, default=0.0,
                    help="rebuild model: cost per flipped bit per step, constant from the first update")
    ap.add_argument("--no-keep-context", action="store_true", help="rebuild model: keep score without the context term")
    ap.add_argument("--new-lr-scale", type=float, default=1.0,
                    help="rebuild model: learning-rate factor for the parameters the prototype lacks")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--every", type=int, default=100, help="updates between progress reports")
    ap.add_argument("--eval", choices=["quick", "full"], default="quick")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = PyTorch default)")
    ap.add_argument("--weights", default="", help="file to save the trained parameters to")
    a = ap.parse_args()

    if a.threads: torch.set_num_threads(a.threads)
    global MAXC
    MAXC = a.maxc
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    if a.model == "transform":
        model = BitMemTransform(a.append_bias, a.keep_bias, a.copy_gain, a.separate_bits, a.identity_copy,
                                a.isolate_bits)
    elif a.model == "rebuild":
        model = BitMemRebuild(a.append_bias, a.flip_bias, a.keep_bias, not a.no_keep_context)
    else:
        model = BitMem(a.append_bias, a.keep_bias)
    model = model.to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters())}", flush=True)
    if a.freeze_bits:
        for n in ("copy_gain", "W2b", "b2b", "Wbits", "bbits"):
            getattr(model, n).requires_grad_(False)
    new = [p for n, p in model.named_parameters() if n in getattr(model, "NEW", ()) and p.requires_grad]
    old = [p for n, p in model.named_parameters() if n not in getattr(model, "NEW", ()) and p.requires_grad]
    groups = [dict(params=old, lr=a.lr)] + ([dict(params=new, lr=a.lr * a.new_lr_scale)] if new else [])
    opt = torch.optim.Adam(groups, lr=a.lr)
    print(f"config: {vars(a)}", flush=True)

    t0 = time.time()
    for it in range(1, a.steps + 1):
        eps = [gen_episode(rng, 20 + rng.integers(a.mixmax - 20), 0) if i % 2 == 0
               else gen_episode(rng, 2 + rng.integers(a.gapmax - 1), 1) for i in range(a.batch)]
        tok, tgt, valid = make_batch(eps, dev)
        ramp = min(max((it / a.steps - a.lstart) / (a.lfull - a.lstart), 0.0), 1.0)
        lam, alpha = a.lambda_max * ramp, a.alpha_max * ramp

        logp, ngets, correct, mem_sum, app_sum, st = model.run(tok, tgt, valid)
        steps = valid.sum()
        loss = (-logp / max(ngets, 1) + lam * mem_sum / steps + alpha * app_sum / steps
                + a.flip_cost * st["flip_sum"] / steps)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if it % a.every == 0 or it == 1:
            print(f"step {it:5d}  loss={float(loss.detach()):.3f}  train acc={100.0 * correct / max(ngets, 1):5.1f}%  "
                  f"mem={float(mem_sum / steps):5.2f}  lambda={lam:.4f}  {time.time() - t0:6.0f}s", flush=True)
            evaluate(model, "mixed stream", 0, 200, 50, 999, dev)
            evaluate(model, "long gap", 1, 1000, 50, 777, dev)
    t1 = time.time()

    print("\n=== final evaluation (unseen lengths, trained on <= 80) ===", flush=True)
    sm = evaluate(model, "mixed stream", 0, 2000, 20, 4343, dev)
    sg = evaluate(model, "long gap", 1, 1000, 100, 5252, dev)
    if a.eval == "full":
        sm = evaluate(model, "mixed stream", 0, 10000, 20, 4344, dev)
        evaluate(model, "long gap", 1, 100000, 20, 5353, dev)
    t2 = time.time()
    print(f"SUMMARY mixed_acc={sm['acc']:.1f} mixed_mem={sm['mem']:.2f} mixed_max={sm['max']} "
          f"noise_app={sm['noise_app']:.3f} gap_acc={sg['acc']:.1f} gap_mem={sg['mem']:.2f} "
          f"gap_max={sg['max']} flips={sm['flips']:.2f} train_s={t1 - t0:.0f} eval_s={t2 - t1:.0f}", flush=True)
    if a.weights:
        torch.save(model.state_dict(), a.weights)


if __name__ == "__main__":
    main()
