"""Time one training update of the main model on the CPU, one thread.

Usage: python runs/py/time_update.py <batch> [--profile]

Prints the median forward and backward time of updates 3 to 8, with the
main recipe's model settings (rebuild, 16 slots, eviction by keep score,
task inc-easy, mixed episodes of up to 49 tokens). --profile also counts the
PyTorch operations (aten::*, nested ones included) of one update.
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "py"))
import numpy as np
import torch

from bitmem import config, task
from bitmem.models import MODELS
from bitmem.task import gen_episode, make_batch

batch = int(sys.argv[1])
torch.set_num_threads(1)
config.MAXC = 16; config.FULL_APPEND = "evict-low"; task.TASK = "inc-easy"
torch.manual_seed(1); rng = np.random.default_rng(1)
model = MODELS["rebuild"](1.0, -30.0, 1.0, True)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
tf, tb = [], []
for it in range(8):
    eps = [gen_episode(rng, 20 + rng.integers(30), 0) if i % 2 == 0
           else gen_episode(rng, 2 + rng.integers(29), 1) for i in range(batch)]
    tok, tgt, valid = make_batch(eps, "cpu")
    t0 = time.time()
    logp, ngets, *_ = model.run(tok, tgt, valid)
    t1 = time.time()
    loss = -logp / max(ngets, 1); opt.zero_grad(); loss.backward(); opt.step()
    tf.append(t1 - t0); tb.append(time.time() - t1)
print(f"batch {batch}: forward {np.median(tf[2:]):.3f} s, backward {np.median(tb[2:]):.3f} s per update")
if "--profile" in sys.argv:
    from torch.profiler import profile
    with profile() as p:
        logp, *_ = model.run(tok, tgt, valid)
        (-logp).backward()
    n = sum(e.count for e in p.key_averages() if e.key.startswith("aten::"))
    print(f"PyTorch operations in one update: {n} ({tok.shape[1]} tokens per episode)")
