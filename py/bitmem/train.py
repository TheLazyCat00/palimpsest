"""Train a memory model on a key-value task with gradients.

runs/py/main.sh trains the main model (--model rebuild) with its recipe;
the defaults below train the prototype model on the task "kv".

Every decision is hard in the forward pass (real bits, deletions, appends);
the backward pass uses the straight-through estimator. The loss is
-log p(value) on GET tokens plus a memory cost (lambda per chunk held, alpha
per append) that ramps up between --lstart and --lfull.
"""
import argparse
import math
import time

import numpy as np
import torch

from . import config, task
from .models import MODELS
from .task import gen_episode, make_batch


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


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["kv", "inc", "inc-easy"], default="kv",
                    help="kv: set and get; inc: also INC tokens that raise a stored value by 1; "
                         "inc-easy: inc with fewer noise tokens and more GETs")
    ap.add_argument("--steps", type=int, default=2000, help="training updates")
    ap.add_argument("--batch", type=int, default=256, help="episodes per update")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lr-decay", choices=["none", "cosine"], default="none",
                    help="cosine: the learning rate falls along a cosine from --lr to --lr-min-frac times --lr")
    ap.add_argument("--lr-min-frac", type=float, default=0.05, help="final learning rate as a fraction of --lr")
    ap.add_argument("--lambda-max", type=float, default=0.005, help="cost per chunk held, per step")
    ap.add_argument("--alpha-max", type=float, default=0.0, help="cost per append, per step")
    ap.add_argument("--lstart", type=float, default=0.5, help="fraction of training where the costs start ramping")
    ap.add_argument("--lfull", type=float, default=0.75, help="fraction of training where the costs reach their max")
    ap.add_argument("--gapmax", type=int, default=30, help="longest noise gap in long-gap training episodes")
    ap.add_argument("--mixmax", type=int, default=80, help="mixed training episodes have 20 to mixmax-1 tokens")
    ap.add_argument("--maxc", type=int, default=64, help="memory slots (the largest possible memory)")
    ap.add_argument("--full-append", choices=["drop", "evict", "evict-low"], default="drop",
                    help="an append into a full memory: drop writes nothing, evict overwrites "
                         "the live chunk written longest ago, evict-low the live chunk with "
                         "the lowest keep score")
    ap.add_argument("--append-bias", type=float, default=0.0, help="initial append gate bias")
    ap.add_argument("--model", choices=list(MODELS), default="prototype",
                    help="rebuild (the main model): chunks attend to each other, keep/delete "
                         "and flip bits; transform (an alternative): new bits for every chunk; "
                         "prototype (the baseline): per-chunk keep/delete")
    ap.add_argument("--flip-bias", type=float, default=-2.0, help="initial flip bias (rebuild model)")
    ap.add_argument("--keep-bias", type=float, default=1.0, help="initial keep bias")
    ap.add_argument("--copy-gain", type=float, default=3.0, help="transform model: initial weight of the old bit")
    ap.add_argument("--separate-bits", action="store_true", help="transform model: own hidden layer for the new bits")
    ap.add_argument("--freeze-bits", action="store_true",
                    help="transform model: never train the bit correction (sanity check: then it copies like the rebuild model)")
    ap.add_argument("--freeze-copy-gain", action="store_true",
                    help="transform model: keep copy_gain at its initial value; train only the correction")
    ap.add_argument("--fixed-copy-grad", action="store_true",
                    help="transform model: the gradient through the old bits ignores the correction")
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
    return ap.parse_args()


def make_model(a):
    if a.model == "transform":
        return MODELS["transform"](a.append_bias, a.keep_bias, a.copy_gain, a.separate_bits,
                                   a.identity_copy, a.isolate_bits, a.fixed_copy_grad)
    if a.model == "rebuild":
        return MODELS["rebuild"](a.append_bias, a.flip_bias, a.keep_bias, not a.no_keep_context)
    return MODELS["prototype"](a.append_bias, a.keep_bias)


def make_optimizer(model, a):
    """Adam with two parameter groups: the prototype's parameters at --lr, the
    parameters a subclass adds (model.NEW) at --lr times --new-lr-scale."""
    if a.freeze_bits:
        for n in model.BITS:
            getattr(model, n).requires_grad_(False)
    if a.freeze_copy_gain:
        model.copy_gain.requires_grad_(False)
    new = [p for n, p in model.named_parameters() if n in model.NEW and p.requires_grad]
    old = [p for n, p in model.named_parameters() if n not in model.NEW and p.requires_grad]
    groups = [dict(params=old, lr=a.lr)] + ([dict(params=new, lr=a.lr * a.new_lr_scale)] if new else [])
    return torch.optim.Adam(groups, lr=a.lr)


def main():
    a = parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    config.MAXC = a.maxc
    config.FULL_APPEND = a.full_append
    task.TASK = a.task
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    model = make_model(a).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters())}", flush=True)
    opt = make_optimizer(model, a)
    print(f"config: {vars(a)}", flush=True)

    base_lrs = [g["lr"] for g in opt.param_groups]
    t0 = time.time()
    for it in range(1, a.steps + 1):
        if a.lr_decay == "cosine":
            f = a.lr_min_frac + (1 - a.lr_min_frac) * 0.5 * (1 + math.cos(math.pi * (it - 1) / max(a.steps - 1, 1)))
            for g, lr in zip(opt.param_groups, base_lrs):
                g["lr"] = lr * f
        # even episodes: mixed stream; odd: set all keys, noise gap, query all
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
                  f"mem={float(mem_sum.detach() / steps):5.2f}  lambda={lam:.4f}  {time.time() - t0:6.0f}s", flush=True)
            evaluate(model, "mixed stream", 0, 200, 50, 999, dev)
            evaluate(model, "long gap", 1, 1000, 50, 777, dev)
    t1 = time.time()

    print(f"\n=== final evaluation (unseen lengths, trained on <= {a.mixmax}) ===", flush=True)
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
