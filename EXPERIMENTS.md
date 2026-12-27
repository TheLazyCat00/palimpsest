# bitmem experiment log

This log records each training change to bitmem, the command that measured
it, and the results. Steps 1, 1b and 2 train the C prototype `bitmem.c` with
evolution strategies; from step 3 on, the runs train the PyTorch models in
`py/bitmem/` with gradients. `README.md` names the main model, and
`DESIGN.md` ("Status") summarises where the results stand.

## How to run the PyTorch models (step 3 on)

`runs/py/sweep.sh <name> [py/train.py options]` trains seeds 1–4 and writes
`runs/py/<name>-s1.log` to `-s4.log`; `runs/py/main.sh <name>` does the same
with the recipe of the main model. `runs/py/explore.sh <list>` runs one
sweep per line of a list file (`runs/py/explore*.txt`) and commits each
finished run and pushes it to the current branch. `python py/train.py --help`
lists the options. On the CPU every run is reproducible: `--seed` seeds both
PyTorch and the episode generator. Runs on the GPU have not been checked
for reproducibility.

## How to run the C prototype (steps 1, 1b and 2)

Every run is reproducible: the program seeds its RNG with a constant, and
each antithetic pair evaluates the same episodes whatever thread runs it.

```bash
gcc -O3 -march=native -fopenmp bitmem.c -o bitmem -lm
```

```bash
runs/run.sh <name> <gens> [VAR=value ...]
```

`runs/run.sh` writes `runs/<name>.log` and `runs/<name>.weights`. The
program reads these environment variables:

| variable | default | effect |
| --- | --- | --- |
| `LAMBDA_MAX` | 0.005 | cost per chunk held, per step, after the ramp |
| `ALPHA_MAX` | 0 | cost per append, per step, after the ramp |
| `LSTART` | 0.5 | fraction of training at which both costs start ramping up |
| `LFULL` | 0.75 | fraction of training at which both costs reach their maximum |
| `GAPMAX` | 30 | longest noise gap in mode-1 (long gap) training episodes |

The evaluation lines report, besides accuracy and memory size:
`append/noise`, the fraction of noise tokens on which the model appended a
chunk; `append/step`, appends per token; and `at-cap`, the fraction of steps
that ended with the memory at its cap of 64 chunks.

## Step 1: stop junk writes on noise tokens

**Problem.** The baseline appends near-duplicate chunks on noise tokens and
relies on the 64-chunk cap; it deletes the junk on GET tokens but never
avoids writing it.

**Changes tried.**
- Turn the memory penalty on earlier and make it larger.
- Add a direct cost per append (`ALPHA_MAX`).
- Train on longer noise gaps (`GAPMAX`), so junk has time to pile up and cost
  something within a training episode.

**Results, seed 12345.** Each run trained for 4000 generations on 4
threads (AVX-512 machine, gcc 13.3). Run A took 7 minutes and run B 10
minutes. Final evaluation, accuracy / average memory / maximum memory:

| test | A-baseline (original settings) | B-early-hard |
| --- | --- | --- |
| mixed, len 100 | 98.3% / 2.20 / 5 | 100% / 2.47 / 7 |
| mixed, len 10k | 96.7% / 2.89 / 5 | 100% / 3.37 / 11 |
| long gap 10 | 100% / 2.83 / 5 | 100% / 2.95 / 6 |
| long gap 1k | 100% / 3.02 / 5 | 100% / 3.15 / 6 |
| long gap 100k | 100% / 3.15 / 6 | 100% / 3.30 / 6 |
| long gap 1M | 100% / 3.00 / 4 | 100% / 3.60 / 4 |
| appends per noise token | 0.000 | 0.000 |

Settings:
- `A-baseline`: original settings.
- `B-early-hard`: `LAMBDA_MAX=0.01 ALPHA_MAX=0.02 LSTART=0.25 LFULL=0.5 GAPMAX=100`.

Both runs stopped writing on noise once the penalty switched on, and memory
stayed bounded up to a 1M-token gap. Before the penalty, both runs appended
on most noise tokens and sat at the 64-chunk cap; the junk habit is what the
model learns without a cost.

The baseline result contradicts the notes in `CLAUDE.md`, where the same
settings kept writing junk. The code is the same; the likely cause is the
machine. `-march=native` vectorises the float sums differently on different
CPUs, so the ES trajectories diverge after a few generations, and the two
runs behave like two random seeds. A single run therefore cannot show
whether the new settings matter. Batch 2 (`runs/batch2.sh`) repeats both
settings on seeds 1–3 to measure how often each setting ends junk-free.

Other observations from these runs:
- Memory averages about 3 chunks, below K = 4, while accuracy stays at 100%
  on long gaps with all 4 keys set. One 16-bit chunk has room for several
  2-bit values, so the model packs more than one fact into a chunk.
- Run A writes a temporary chunk on each `GET` token and deletes it on the
  next step (trace: `85fe` appears on every `GET(3)`). Run B does not.
- Run B's memory reaches 11 chunks on the 10k mixed stream, against 5 for
  run A, so B is slightly less tight in that test.

**Results, seeds 1–3** (`runs/batch2.sh`). Final evaluation, accuracy on the
1M-token long gap (20 queries per run, so ±10 percentage points) and on the
10k mixed stream, then appends per noise token:

| seed | A-baseline | B-early-hard |
| --- | --- | --- |
| 12345 | 100% / 96.7%, 0 appends: clean | 100% / 100%, 0 appends: clean |
| 1 | 50% / 42%, memory ≈ 1 chunk: collapsed | 45% / 26%, memory ≈ 0: collapsed |
| 2 | 80% / 63%, 0.25 appends, memory at cap: junk | 75% / 83%, 1.0 appends, memory ≈ 7: junk |
| 3 | 30% / 35%, memory ≈ 0.5: collapsed | 35% / 26%, memory ≈ 0: collapsed |

The step-1 settings do not fix junk writes. Within each seed both settings
end in the same state, because both start from the same initial weights.

The initial weights decide the outcome. Memory size at generation 1,
before any training step:

| seed | memory at gen 1 | outcome |
| --- | --- | --- |
| 12345 | 42 | learned |
| 2 | 38 | learned |
| 1 | 1 | collapsed |
| 3 | 0 | collapsed |

When the random initial append gate is mostly closed, the model writes
nothing, every small change to the write weights leaves the fitness
unchanged, and ES finds no direction to improve. Memory collapses before
the penalty switches on. The earlier collapse noted in `CLAUDE.md` used a
different write path and a penalty from the start, so these runs cannot
show its cause, but the same initialisation trap may have played a part.

Run `B-early-hard-s2` shows a second kind of junk: it appends on every noise
token but deletes almost as fast, so memory stays near 7 chunks. The append
cost of 0.02 did not stop this turnover.

**Conclusion.** Step 1 is not solved. Two problems come first:
1. Collapse at initialisation (2 of 4 seeds). Candidate fix: start the
   append gate open, as the keep bias already starts at +1, so every run
   begins by writing.
2. Junk in runs that learn (1 of 2 learning seeds for each setting).
   Only worth measuring once every seed learns.

## Step 1b: start the append gate open

**Design.** `APPEND_BIAS` sets the starting bias of the append gate
(`P[O_BA]`); unset keeps the random value, as before. With
`APPEND_BIAS=2`, seeds 1 and 3 start with 16–30 chunks in memory at
generation 1, against 0–1 before. Script: `runs/batch3.sh`, settings A and B
from step 1 on seeds 1–4, about 9 minutes per run.

**Results.** Final evaluation on the 10k mixed stream and the 1M-token long
gap: accuracy, average / maximum memory, appends per noise token. The 1M
test asks only 20 questions, so its accuracy is ±10 percentage points.

| run | mixed 10k | long gap 1M |
| --- | --- | --- |
| A seed 1 | 99.9%, 4.3 / 14, 0.50 | 100%, 5.3 / 15, 0.50 |
| A seed 2 | 66.9%, 49.7 / 64, 0.69 | 90%, 7.4 / 47, 1.00 |
| A seed 3 | 81.4%, 35.3 / 64, 0.85 | 85%, 64 / 64 (full) |
| A seed 4 | 43.5%, 59.2 / 64, 0.05 | 90%, 64 / 64 (full) |
| B seed 1 | 77.2%, 6.3 / 21, 1.00 | 80%, 5.3 / 15, 1.00 |
| B seed 2 | 65.9%, 48.0 / 64, 0.23 | 95%, 6.0 / 8, 0.25 |
| B seed 3 | 41.2%, 57.2 / 64, 0.22 | 90%, 64 / 64 (full) |
| B seed 4 | 60.7%, 45.6 / 64, 0.37 | 90%, 5.8 / 25, 0.50 |

"Full" marks a memory that stays at the 64-chunk cap for the whole test.
The append counter counts only appends that happened, so a full memory
reports 0 appends per noise token even though the model keeps trying to
write.

- **The collapse is gone.** All 8 runs learn the task (80–100% on the long
  gap), including seeds 1 and 3, which collapsed with a random gate.
- **No run is free of junk.** Every run appends on a quarter or more of
  the noise tokens. Six of the 8 runs fill the cap on the 10k mixed stream
  and lose accuracy there. Only A seed 1 and B seed 1 keep memory small,
  by deleting junk almost as fast as they write it.
- **Setting B is no better than setting A.**

**Why the penalty does not remove junk.** Training episodes are short:
mixed streams have at most 79 tokens, so junk written at 0.5 chunks per
noise token adds roughly 20 chunks before the episode ends. At
`LAMBDA = 0.005` that costs about 0.1 in fitness, less than the
log-probability gained by answering a few more questions correctly.
Only test sequences of 10k tokens let the junk reach the cap. ES ranks
candidates by fitness, so a cost this small hardly changes the ranking.

## Step 2: faster experiments

**Design.**
- Each chunk keeps a ±1 float copy of its bits, filled when the chunk is
  appended, so reading and the keep decision are dot products. Results are
  bit-identical to before (checked on 250 generations, seed 1).
- `EVAL=quick` replaces the 3M-step final evaluation with a 2,000-token
  mixed stream and a 1,000-token long gap.
- A `SUMMARY` line at the end of each run gives accuracy, memory, appends
  per noise token, and training and evaluation time.
- `POP`, `NEPS`, `LR`, `SIGMA` and `EVERY` set the ES population, episodes
  per generation, learning rate, noise size and report interval.
- `runs/sweep.sh <name> <gens> [VAR=value ...]` trains seeds 1–4 in
  parallel, one thread each, and prints their `SUMMARY` lines.

**Results: cheaper ES does not learn.** `runs/batch4.sh`, 2,000 generations,
`APPEND_BIAS=2`, default penalty schedule (on from generation 1,000):

| config | cost per generation vs. 256 × 24 | mixed 2k accuracy, seeds 1–4 | time per run |
| --- | --- | --- | --- |
| S1: `POP=64 NEPS=16 LR=0.05` | 1/6 | 23.6, 29.4, 25.8, 31.6% | 2 min |
| S2: `POP=64 NEPS=16 LR=0.1` | 1/6 | 24.2, 25.7, 24.4, 26.3% | 1.6 min |
| S3: `POP=128 NEPS=16 LR=0.05` | 1/3 | 26.9, 26.8, 42.6, 31.3% | 4 min |

Chance is 25%. For comparison, the 256 × 24 runs of step 1b reached 67–88%
by generation 2,000. ES needs its large population to find a useful update
direction for this model, so the experiment loop cannot get much faster
while training stays ES.

## Step 3: gradient training (PyTorch)

**Design.** `py/bitmem.py` (now the package `py/bitmem/`, see
[the refactor](#refactor-the-pytorch-code-into-a-package)) ports the
`bitmem.c` model and task to PyTorch.
The forward pass makes every decision hard; the backward pass uses the
straight-through estimator: it differentiates each hard decision as if it
were the probability behind it (sigmoid for gates, tanh for bits). The
memory is 64 slots with an `alive` flag. A deleted chunk keeps its bits in
its slot with weight 0, so the gradient still measures how keeping it would
have changed later reads. Appends go to the free slot written longest ago.
`python py/train.py --help` lists the options; `runs/py/sweep.sh` trains
seeds 1–4 in parallel. PyTorch 2.15 (CPU), one thread per run.

The first version produced NaN after a few updates: with an empty memory,
the read divided by 1e-6, and the gradient for deleted chunks overflowed.
The read now clamps each attention factor to at most 1 and divides by at
least 1, which leaves the forward pass unchanged whenever memory holds a
live chunk.

**Learning rate and batch size** (`runs/py/lr-sweep.sh`, seed 1, no memory
penalty). Accuracy on the 2k mixed stream and the 1k long gap:

| run | updates | accuracy | time |
| --- | --- | --- | --- |
| batch 256, lr 1e-2 | 600 | 86.4% / 87.8% | 4.6 min |
| batch 64, lr 1e-2 | 1500 | 89.5% / 95.2% | 5.1 min |
| batch 64, lr 3e-2 | 1500 | 45.3% / 39.8% (unstable) | 5.2 min |
| batch 64, lr 3e-3 | 1500 | 71.2% / 70.8% | 5.1 min |

ES needed about 28 CPU-minutes (7 minutes on 4 threads) to reach similar
accuracy; gradients need about 5 CPU-minutes. Without a penalty, every run
appends on almost every noise token.

**Memory penalty** (`runs/py/sweep.sh G1-penalty --steps 2000 --batch 64
--lr 1e-2`, default schedule: off until update 1,000, then ramping to
λ = 0.005 at update 1,500):

| seed | accuracy at update 1,000 (training batch) | final accuracy, 2k mixed / 1k gap | appends per noise token |
| --- | --- | --- | --- |
| 1 | 79.8% | 54.8% / 57.5% | 0.35 |
| 2 | 56.5% | 39.1% / 35.2% | 0.42 |
| 3 | 85.1% | 46.2% / 47.8% | 0.49 |
| 4 | 86.6% | 49.2% / 39.8% | 0.40 |

- All four seeds learn before the penalty starts, with the append gate at
  its random initial value. ES collapsed on half the seeds under the same
  initialisation.
- The penalty removes useful memory, not junk. Memory shrinks to 1–2
  chunks, fewer than the 4 facts need, accuracy drops by 25–40 points, and
  the model still appends on 35–49% of noise tokens.

A likely cause: the penalty's gradient reaches every keep decision on every
step, while the benefit of a chunk reaches its keep decisions only through
the `GET` tokens that read it. The dense penalty gradient outweighs the
sparse benefit, and deleting a chunk lowers the penalty faster than not
writing it does.

**Smaller memory costs and an append cost** (prototype model,
`runs/py/sweep.sh <name> --steps 2000 --batch 64 --lr 1e-2` plus the
options below, default schedule). Final accuracy on the 2k mixed stream for
seeds 1–4, then appends per noise token:

| run | options | 2k mixed accuracy | appends per noise token |
| --- | --- | --- | --- |
| G1 | `--lambda-max 0.005` | 54.8, 39.1, 46.2, 49.2% | 0.35–0.49 |
| G2 | `--lambda-max 0.001` | 34.5, 51.2, 68.5, 78.1% | 0.55–0.89 |
| G3 | `--lambda-max 0.0003` | 46.8, 77.7, 98.8, 47.2% | 0.64–1.00 |
| G4 | `--lambda-max 0 --alpha-max 0.02` | 86.6, 83.9, 71.5, 74.4% | 0.35, 0.77, 0.10, 0.12 |

Without a penalty the same setting reaches 80–95% and appends on almost
every noise token.

- A smaller memory cost does less damage but still costs accuracy on most
  seeds, and it does not reduce junk writes.
- A cost on appends alone keeps accuracy close to the unpenalised runs and
  reduces junk writes to 10–12% of noise tokens on seeds 3 and 4. It acts
  on writing, where the junk comes from, instead of on keeping.
- Junk remains: seed 2 still writes on 77% of noise tokens, and memory
  reaches the 64-chunk cap on the mixed stream in three of four seeds.

## Step 4: the rebuild model

**Design.** `--model rebuild` replaces the keep/delete stage with the
rebuild stage from `DESIGN.md`; reading, predicting and appending stay the
same as in the prototype.

1. Each chunk attends over the live chunks, itself included, with a query
   computed from its own bits and the token.
2. A network with 32 hidden units takes the chunk's bits, the token
   vector, the chunk's attention result and the global read vector.
3. It outputs a keep decision and 16 flip decisions. A kept chunk becomes
   the old chunk XOR the flip mask; in the ±1 encoding a flip negates a
   bit.

The flip weights start near zero and the flip biases at −2, so the untrained
model copies every chunk unchanged while the flip gates still receive a
gradient. A first version started with larger flip weights and flipped about
30 bits per step before training. The model has 5,798 parameters against
2,646 for the prototype, and a step costs about 4 times as much on the CPU,
because every chunk attends over all 64 slots. The output adds `flips/step`,
the number of bits flipped in kept chunks per step.

**Results.** (pending: `R0-rebuild-nopenalty`, seeds 1–4, no penalty)

**Results, first versions** (seed 1–4, no penalty, `--batch 64 --lr 1e-2`).
The rebuild model does not learn:

- `R0`: the keep decision went through a hidden layer with random output
  weights, which deleted about a fifth of the chunks at random on every
  step. Memory stayed near empty and accuracy at chance after 800 updates.
  Fix: start the keep weights near zero.
- `R1`, with that fix: still 22–33% after 800 updates, against 58–66% for
  the prototype. Stopped at 800 updates.
- Diagnosis on seed 1 (`runs/py/diag-rebuild.sh`, 800 updates), final
  accuracy on the 2k mixed stream:

  | run | change | accuracy | memory in training |
  | --- | --- | --- | --- |
  | D1 | no flips (`--flip-bias -30`) | 39.6% | falls to about 1 chunk |
  | D2 | `--lr 3e-3` | 27.9% | falls from 22 to 0.9 chunks |
  | D3 | `--keep-bias 3 --flip-bias -4` | 24.7% | falls to about 1 chunk |
  | D4 | D2 and D3 together | 27.0% | 10–18 chunks; 215 flips per step in evaluation |

  Even with a keep bias of 3, training drives memory down to about one
  chunk, so the keep network learns to delete. In the prototype, a keep
  decision depends only on the chunk's bits and the token, so a gradient
  that deletes one kind of chunk affects only similar chunks. In the
  rebuild model every keep decision also sees the shared read vector and
  the chunk context, so a gradient toward deleting reaches all chunks.

- `R2`: the keep score is now the prototype's score plus the context term,
  whose weights start near zero, so the untrained model decides exactly
  like the prototype.

- Isolation on seed 1 (`runs/py/diag-rebuild2.sh`, 400 updates, no
  penalty). Training-batch accuracy at update 400, then final accuracy on
  the 2k mixed stream:

  | run | flips | context term in keep | new-parameter lr | update 400 | final |
  | --- | --- | --- | --- | --- | --- |
  | prototype (L2) | none | none | – | 58.4% | – |
  | E1 | off | off | 1e-2 | 64.7% | 53.8% |
  | E2 | on | off | 1e-2 | 31.0% | 31.3% |
  | E3 | off | on | 1e-2 | 52.9% | 51.9% |
  | E4 | on | on | 1e-3 | 49.2% | 41.7% |

  With both new parts off, the rebuild model learns like the prototype, so
  the shared code is sound. The flips break learning; the context term
  does not. A straight-through gradient treats a flip as a small, smooth
  change, but a flip is a hard switch that can destroy a stored fact. Every
  bit of every live chunk receives such a gradient on every step, the flip
  decisions drift, and each flip that fires corrupts memory.

- `R3`: rebuild with the context term and flips off (`--flip-bias -30`),
  seeds 1–4, 2,000 updates, no penalty (`runs/py/sweep.sh
  R3-rebuild-ctx-noflips`), 35 minutes per run on one CPU thread:

  | seed | 2k mixed | 1k gap | average / max memory, mixed |
  | --- | --- | --- | --- |
  | 1 | 79.6% | 100% | 62.1 / 63 |
  | 2 | 68.2% | 63.0% | 5.7 / 25 |
  | 3 | 85.2% | 90.0% | 24.9 / 63 |
  | 4 | 99.3% | 99.2% | 19.2 / 63 |

  Every seed learns, and seed 4 is the most accurate gradient-trained run so
  far. Training is unsteady: training-batch accuracy swings by 20–30 points
  between checkpoints (seed 2: 79%, 51%, 41%, 74%, 51%, 76% from update
  1,000 on). Without a penalty, junk fills memory in three of four seeds.
  `P0` runs the prototype with the same settings as the baseline.

- `P0`: the prototype with the same settings (seeds 1–4, 2,000 updates, no
  penalty), 6.5 minutes per run. 2k mixed accuracy, rebuild `R3` against
  prototype `P0`:

  | seed | R3 rebuild (context, no flips) | P0 prototype |
  | --- | --- | --- |
  | 1 | 79.6% | 73.0% |
  | 2 | 68.2% | 41.7% |
  | 3 | 85.2% | 76.2% |
  | 4 | 99.3% | 58.3% |
  | mean | 83.1% | 62.3% |

  The rebuild model is more accurate on every seed. Both trainings are
  unsteady, so a single final value per run is noisy: seed 1 of the
  prototype reached 89.5% after 1,500 updates in `L2`, against 73.0% after
  2,000 updates here.

## Step 5: quick screening runs

**Design.** `--maxc` sets the number of memory slots and `--mixmax` the
longest mixed training episode. Quick settings: `--steps 600 --maxc 16
--mixmax 50`. Time per update for the rebuild model on one CPU thread:
0.95 s at 64 slots and mixed episodes up to 79 tokens, 0.30 s at 16 slots,
0.23 s at 16 slots and episodes up to 49 tokens. With 600 instead of 2,000
updates, a 4-seed sweep of the rebuild model takes 2.3 minutes instead of
35.

**Validation.** The quick settings repeat the comparison of `R3` and `P0`
(`runs/py/Q-R3-rebuild-ctx-s*`, `runs/py/Q-P0-prototype-s*`). Final 2k
mixed accuracy:

| | rebuild with context, no flips | prototype |
| --- | --- | --- |
| full runs (`R3`, `P0`) | 83.1% mean; better on 4 of 4 seeds | 62.3% |
| quick runs | 56.9% mean (52.2, 69.9, 45.4, 60.0); better on 3 of 4 seeds | 50.4% (48.2, 44.0, 38.6, 70.7) |

After 600 updates both models are early in training, and the difference
between seeds is as large as a moderate difference between models. Quick
runs detect large effects; a close result needs a full run.

**Flips with a cost** (rebuild with context and flips, quick settings,
no memory penalty). 2k mixed accuracy for seeds 1–4 and flipped bits per
step in evaluation:

| run | option | accuracy | mean | flips per step |
| --- | --- | --- | --- | --- |
| Q-F0 | no flip cost | 29.1, 29.6, 32.3, 35.5% | 31.6% | 1.7–39.7 |
| Q-F1 | `--flip-cost 0.01` | 34.1, 29.6, 36.8, 37.8% | 34.6% | 0.25–11.1 |
| Q-F2 | `--flip-cost 0.05` | 30.9, 36.4, 66.9, 43.1% | 44.3% | 0.01–0.32 |

The flip cost suppresses flips, but accuracy stays below the model without
flips (56.9%). At a cost of 0.05 the model almost never flips, so its
forward pass matches the model without flips, and it still learns worse.
The flip outputs share the hidden layer `u` with the keep decision. Their
straight-through gradient reaches that layer from 16 bits of every chunk on
every step, and this noise disturbs the keep decisions even when no flip
fires. Flips trained with the straight-through estimator are therefore
dropped from the rebuild model; a chunk changes by deletion and a new
append.

## Step 6: an append cost against junk writes

**Design.** `--alpha-max` charges a cost per append, per step, instead of
per chunk held. A chunk held for many steps costs once, so the cost
discourages writing rather than remembering. The cost ramps up like the
chunk cost (`--lstart 0.5 --lfull 0.75`). Rebuild model with context, no
flips (`--flip-bias -30`), batch 64, learning rate 1e-2, 16 slots.

| run | settings | 2k mixed accuracy, seeds 1–4 | mean | appends per noise token |
| --- | --- | --- | --- | --- |
| Q-A1 | quick, `--alpha-max 0.02` | 60.7, 59.1, 46.5, 50.2% | 54.1% | 0.32–0.67 |
| Q-A2 | quick, `--alpha-max 0.05` | 30.9, 52.0, 48.7, 47.1% | 44.7% | 0.002–0.058 |
| M-A2 | 2,000 updates, `--alpha-max 0.05` | 49.1, 56.7, 97.0, 69.0% | 68.0% | 0.000–0.254 |

Logs: `runs/py/Q-A1-appendcost-0.02-s*`, `runs/py/Q-A2-appendcost-0.05-s*`,
`runs/py/M-A2-appendcost-0.05-s*`.

An append cost of 0.05 removes junk writes. In M-A2, seed 3 reaches 97.0%
with no appends on noise tokens and 3.5 chunks on average, the clean memory
that the ES prototype never found. Seeds 1 and 2 stop writing too early:
they hold about 1 and 4 chunks and stay near 50%. The cost starts at update
1,000, when these seeds have not yet learned to use the memory, so the cost
removes writes before they pay off. A cost that starts later or ramps more
slowly is the next thing to try.

## Step 7: the transform model

**Design.** The rebuild model edits the state: it keeps or deletes chunks
and appends a new one. The transform model (`--model transform`) computes
the new state instead. For every slot it outputs a full new chunk, 16 new
bits and an `exists` decision (the keep gate of the rebuild model). New bit
j is sign(copy_gain · old bit j + correction_j); the correction comes from a
network on [chunk; token; context; read]. copy_gain starts at 3 and the
correction's weights near 0, so the untrained model copies every chunk.
Rounding to ±1 at every step removes small errors before they accumulate.

Options for the bit network:

- `--separate-bits`: the bits get their own hidden layer instead of sharing
  the keep decision's hidden layer `u`.
- `--isolate-bits`: the bit network's inputs are detached, so its gradient
  trains only its own weights.
- `--identity-copy`: the backward pass treats the copy of the old bits as the
  identity, so the gradient passes through a chunk's bits unchanged over
  many steps.
- `--freeze-bits`: the bit network keeps its initial weights. The model
  then copies every chunk and should match the rebuild model without flips.

All runs use the quick settings with batch 64, learning rate 1e-2 and no
memory cost (`--lstart 2 --lfull 3`). The bar is the rebuild model without
flips under the same settings, 56.9% (Q-R3).

| run | options | 2k mixed accuracy, seeds 1–4 | mean | changed bits per step |
| --- | --- | --- | --- | --- |
| Q-T1 | shared hidden layer | 30.0, 28.8, 28.7, 28.0% | 28.9% | 0.04–1.87 |
| Q-T2 | `--separate-bits` | 39.3, 37.1, 30.6, 25.2% | 33.1% | 0.05–0.40 |
| Q-T3 | `--separate-bits --identity-copy` | 25.5, 27.0, 29.8, 24.6% | 26.7% | 0.09–4.97 |
| Q-T4 | `--identity-copy` | 24.7, 28.0, 26.4, 26.1% | 26.3% | 0.06–3.11 |
| Q-T5 | `--freeze-bits` | 52.5, 49.7, 56.0, 43.8% | 50.5% | 0 |
| Q-T6 | `--freeze-bits --identity-copy` | 40.7, 38.2, 35.2, 47.1% | 40.3% | 0 |
| Q-T7 | `--separate-bits --isolate-bits` | 24.9, 25.0, 39.7, 34.4% | 31.0% | 0.01–1.15 |

Logs: `runs/py/Q-T<n>-*-s*`.

- With the bit network frozen (T5), the transform model learns about as
  well as the rebuild model, so the code that copies the bits is correct.
- Training the bit network ruins learning in every variant, even when the
  bits barely change: T7 seed 2 changes 0.01 bits per step and stays at
  chance. The forward pass then almost equals a copy, so the training
  dynamics, not the changed bits, cause the failure.
- Isolating the bit network's inputs (T7) does not help, so its gradient
  does not damage the shared parameters through its inputs. The remaining
  path runs through the memory itself: the gradient with respect to an old
  bit is copy_gain times the straight-through slope at copy_gain · bit +
  correction. Training moves copy_gain and the correction, which changes
  that slope, and with it how strongly gradients pass back through the
  memory over many steps. T6 supports this: changing only the backward
  pass of the copy, with the forward pass identical to T5, costs 10 points.
- The identity copy (T3, T4, T6) is worse than the straight-through copy.

**Follow-up: what carries the damage.** Two more options isolate the
remaining gradient paths:

- `--freeze-copy-gain` keeps copy_gain at 3 and trains only the correction.
- `--fixed-copy-grad` keeps the forward pass and gives the old bits the
  gradient of tanh(copy_gain · old bit) without the correction, the same
  memory path as with a frozen bit network. The correction keeps its own
  gradient, tanh′(copy_gain · old bit + correction).

All four runs use `--separate-bits --freeze-copy-gain`.

| run | further options | 2k mixed accuracy, seeds 1–4 | mean | changed bits per step |
| --- | --- | --- | --- | --- |
| Q-T8 | `--isolate-bits` | 33.3, 37.4, 33.4, 46.0% | 37.5% | 0.04–2.34 |
| Q-T9 | none | 29.6, 32.2, 31.5, 26.5% | 30.0% | 0.03–0.67 |
| Q-T10 | `--isolate-bits --fixed-copy-grad` | 56.8, 52.8, 50.3, 52.5% | 53.1% | 0.52–2.71 |
| Q-T11 | `--fixed-copy-grad` | 33.8, 35.6, 60.9, 27.8% | 39.5% | 0.10–1.00 |

- A fixed copy_gain alone (T8) does not help: T8 changes about 0.05 bits
  per step and still learns more slowly than T5 from the first evaluation.
- T10 learns as well as the frozen bit network (T5, 50.5%) and close to the
  rebuild model (56.9%), while it changes 0.5 to 2.7 bits per step. The bit
  network's gradient damaged learning through two paths, and both must be
  closed:
  1. its inputs, which share the chunk attention, the embeddings and the
     memory (closed by `--isolate-bits`);
  2. the slope of the copy, which the correction changes. Near a flip the
     slope grows and sends large gradients back through the memory into
     earlier steps (closed by `--fixed-copy-grad`).
- T10 does not beat the frozen bit network: the key-value task needs no
  change inside a chunk, since deleting a chunk and appending a new one
  already overwrites a value. Whether trained bit changes help needs a task
  where a remembered value must change gradually, such as text.

## Refactor: the PyTorch code into a package

The single file `py/bitmem.py` became the package `py/bitmem/`, run with
`python py/train.py` (same options):

| module | content |
| --- | --- |
| `config.py` | sizes; `MAXC` is set from `--maxc` |
| `task.py` | the key-value task and batching |
| `ste.py` | hard gates and bits with straight-through gradients |
| `attention.py` | attention weights over live slots, shared by all models |
| `models/prototype.py` | `Prototype`: read, predict, keep/delete, append, and the step loop |
| `models/rebuild.py` | `Rebuild`: chunk attention, keep with context, flips |
| `models/transform.py` | `Transform`: new bits for every chunk |
| `train.py` | options, training loop, evaluation |

The refactor changes no computation. Short runs of all three models (20
updates, batch 16) print the same losses, accuracies and memory sizes, to
the last digit, as the single file.

## Step 8: a wide screen of the transform model

**Design.** `runs/py/explore.sh <list>` runs `runs/py/sweep.sh` once per
line of a list file, skips configurations whose logs exist, and commits the
logs after each configuration. Its output goes to `runs/py/<list>.out`.
Quick settings, 4 seeds per configuration.

**Phase 1** (`runs/py/explore1.txt`): one change at a time around Q-T10
(transform, `--separate-bits --isolate-bits --fixed-copy-grad
--freeze-copy-gain`, copy_gain 3, lr 1e-2, no memory cost). 2k mixed
accuracy:

| run | change | seeds 1–4 | mean |
| --- | --- | --- | --- |
| Q-T10 | none | 56.8, 52.8, 50.3, 52.5% | 53.1% |
| X09 | `--append-bias 1` | 68.8, 48.3, 60.1, 43.7% | 55.2% |
| X07 | `--new-lr-scale 0.3` | 61.0, 42.7, 43.6, 32.7% | 45.0% |
| X10 | append cost 0.02 | 44.1, 38.7, 43.9, 51.7% | 44.6% |
| X02 | copy_gain 2 | 37.2, 51.0, 51.5, 38.3% | 44.5% |
| X11 | append cost 0.05, ramp 0.3–0.9 | 46.1, 37.1, 56.4, 36.6% | 44.1% |
| X08 | `--keep-bias 2` | 58.0, 32.1, 53.2, 29.6% | 43.2% |
| X01 | copy_gain 1 | 52.6, 37.0, 42.5, 36.0% | 42.0% |
| X03 | copy_gain 5 | 50.0, 42.6, 40.0, 33.8% | 41.6% |
| X04 | copy_gain trained | 35.6, 42.3, 46.3, 33.1% | 39.3% |
| X12 | chunk cost 0.005 | 41.4, 33.4, 35.2, 39.5% | 37.4% |
| X05 | lr 3e-3 | 36.9, 34.6, 33.9, 36.3% | 35.4% |
| X06 | lr 3e-2 | 40.5, 23.5, 36.7, 34.3% | 33.8% |

- An append gate that starts open (X09) is the only change at or above
  T10, as with evolution strategies (step 1b).
- copy_gain 3 beats 1, 2 and 5, and a frozen copy_gain beats a trained one.
- lr 1e-2 beats 3e-3 and 3e-2 clearly.
- The slow append-cost ramp (X11) gives the cleanest memory: seeds 1 and 3
  append on 0.7% of noise tokens and hold 1.7 and 4.5 chunks, at lower
  accuracy. The chunk cost (X12) starves the memory (0.6–2.0 chunks).
- Nearly every change scores 8–19 points below T10, and one seed varies by
  about ±10 points, so T10's mean may be high by luck. Only large gaps
  (X09, the learning rates) are reliable.

**Phase 2** (`runs/py/explore2.txt`): the task "inc" (`--task inc`). INC(k)
raises the value of key k by 1 modulo 4, so a stored value must change. In
the mixed stream, 10% of the tokens are SETs, 10% INCs, 15% GETs. A model
that ignores INC tokens and answers the last SET scores 54.3%.

| run | model | seeds 1–4 | mean |
| --- | --- | --- | --- |
| Y01 | prototype | 32.1, 33.3, 29.6, 33.4% | 32.1% |
| Y02 | rebuild, no flips | 30.4, 28.1, 29.3, 30.0% | 29.5% |
| Y03 | transform, frozen bits | 31.6, 28.6, 34.9, 33.2% | 32.1% |
| Y04 | transform as Q-T10 | 30.6, 27.7, 32.7, 33.4% | 31.1% |

No model learns the task in 600 updates; all stay below the 54.3% that
ignoring INC would give, so they have not even learned SET and GET. With
fewer SETs and GETs per episode and a harder rule, the task needs more
updates than the quick settings give. The comparison between the models
is therefore open.

## Step 9: rebuild against transform on the task "inc-easy"

**Design.** The task "inc-easy" (`--task inc-easy`) is the task "inc" with
15% SETs, 15% INCs, 30% GETs and 40% NOISE in the mixed stream, so a short
run sees twice as many GETs. Ignoring INC and answering the last SET
scores 53.9%; a model above that has learned something about INC. Quick
settings, no memory cost (`runs/py/explore3.txt`).

| run | model | 2k mixed accuracy, seeds 1–4 | mean |
| --- | --- | --- | --- |
| Z01 | rebuild | 37.2, 33.8, 33.9, 36.9% | 35.5% |
| Z02 | rebuild, `--append-bias 1` | 69.2, 45.6, 38.1, 46.5% | 49.9% |
| Z03 | transform (Q-T10 options), `--append-bias 1` | 32.6, 58.4, 49.7, 36.4% | 44.3% |
| Z04 | transform, `--freeze-bits --append-bias 1` | 44.7, 41.8, 45.5, 45.4% | 44.4% |

- The open append gate helps the rebuild model by 14 points (Z01 against
  Z02).
- Training the bits gains nothing over frozen bits (Z03 against Z04), even
  on a task where a value must change: the transform model changes about
  1 bit per step, but the changes do not raise accuracy.
- Two runs pass 53.9%: Z02 seed 1 (69.2%) and Z03 seed 2 (58.4%). Most runs
  are still learning plain SET and GET after 600 updates, so full-length
  runs of Z02 and Z03 follow.

**Full-length runs** (2,000 updates, `runs/py/explore4.txt`), both with
`--append-bias 1`. Final 2k mixed accuracy, and the mixed accuracy of the
progress evaluations (length 200) every 250 updates:

| run | model | final, seeds 1–4 | mean | progress evaluations, best and last per seed |
| --- | --- | --- | --- | --- |
| M-Z02 | rebuild | 39.8, 55.4, 37.3, 62.6% | 48.8% | 69→40, 64→55, 64→37, 70→63% |
| M-Z03 | transform | 42.8, 33.6, 55.2, 52.1% | 45.9% | 71→43, 78→34, 82→55, 53→52% |

- Neither model wins at the end: the means differ by less than the seeds.
- Training is unstable in both. Most runs peak between updates 1,000 and
  1,500 and then lose 10 to 45 points. The transform model peaks higher
  (78% and 82% on seeds 2 and 3, against at most 70% for the rebuild model)
  and also falls further.
- Most runs end with the memory at or near its 16 slots, since no memory
  cost applies. Two causes fit the decline: a learning rate of 1e-2 that
  stays constant to the end, and a full memory that blocks new appends.
- The choice between the models therefore waits until training is
  stable. The higher peaks are the transform model's first sign of an
  advantage, on a task where values change.

## Step 10: a learning-rate decay

**Design.** `--lr-decay cosine` lowers the learning rate along a cosine
from `--lr` to `--lr-min-frac` (default 0.05) times `--lr` over training.
Full-length runs (2,000 updates) on "inc-easy" with `--append-bias 1` and
the decay from 1e-2 to 5e-4 (`runs/py/explore5.txt`). The append cost is
0.05, ramped between 30% and 90% of training (as X11).

| run | model | memory cost | final 2k mixed accuracy, seeds 1–4 | mean |
| --- | --- | --- | --- | --- |
| M-Z02 | rebuild, no decay | none | 39.8, 55.4, 37.3, 62.6% | 48.8% |
| M-Z03 | transform, no decay | none | 42.8, 33.6, 55.2, 52.1% | 45.9% |
| S01 | rebuild | none | 55.6, 83.9, 50.5, 49.2% | 59.8% |
| S02 | transform | none | 58.4, 47.6, 69.5, 53.1% | 57.2% |
| S03 | rebuild | append cost | 44.4, 57.2, 56.5, 50.5% | 52.2% |
| S04 | transform | append cost | 49.9, 46.7, 57.7, 49.6% | 51.0% |

- The decay raises both models by about 11 points. S01 seed 2 reaches
  83.9%, with a steady curve to the end; the INC rule is learnable.
- Training is still unstable. S01 seed 1 peaks at 81% (progress
  evaluation) and training accuracy 89% at update 1,000, then falls to 56%
  and 65%: training accuracy falls with the test accuracy, so the decline
  is not only a failure on longer streams.
- Long streams fail too. S03 seed 1 ends with training accuracy 86% on
  episodes of at most 50 tokens, but 44% on the 2,000-token test stream,
  where it holds 15 chunks against 4 on the long-gap test.
- The append cost keeps fewer chunks on some seeds and costs about 7
  points.
- The rebuild and transform models are still tied (59.8% against 57.2%).

## Step 11: longer training episodes

**Design.** As S01 and S02 of step 10, but training episodes are mixed
streams of up to 200 tokens (`--mixmax 200`) instead of 50, and long-gap
episodes have gaps of up to 30 tokens (`runs/py/explore6.txt`). An update
takes about three times as long (32–36 minutes per 4-seed sweep on the
CPU).

| run | model | final 2k mixed accuracy, seeds 1–4 | mean | long gap, mean |
| --- | --- | --- | --- | --- |
| S01 | rebuild, episodes ≤ 50 | 55.6, 83.9, 50.5, 49.2% | 59.8% | 58.5% |
| S02 | transform, episodes ≤ 50 | 58.4, 47.6, 69.5, 53.1% | 57.2% | 53.3% |
| L01 | rebuild, episodes ≤ 200 | 62.1, 60.2, 46.4, 65.4% | 58.5% | 70.2% |
| L02 | transform, episodes ≤ 200 | 60.6, 54.4, 26.6, 53.9% | 48.9% | 56.1% |

- Longer episodes do not raise the mixed accuracy. They raise the
  rebuild model's long-gap accuracy by about 12 points.
- The progress curves show what causes the late drops. Each drop comes
  with a full memory: L01 seed 3 holds 15.3 of 16 chunks on average at
  update 1,250, the fraction of steps at the cap rises from 0.12 to 0.90,
  appends on noise fall from 0.73 to 0.16, and accuracy on 200-token
  streams falls from 80% to 50%. When the model deletes chunks again,
  accuracy recovers (76% at update 1,500). L02 seed 3 swings the same way
  three times and ends full (cap fraction 0.99, 26.6%).
- A full memory blocks learning. The append step writes only into a free
  slot (`models/prototype.py`), so at the cap an append writes nothing and
  its gate and bits get no gradient. The model can only escape by learning
  to delete, and nothing in the loss pushes it there directly.
- Long test streams fail for the same reason: the failing seeds sit at the
  cap on the 2,000-token stream (L01 seed 3: cap fraction 0.92).

## Step 12: eviction from a full memory

**Design.** `--full-append evict`: an append into a full memory overwrites
the live chunk written longest ago, so appends and their gradient never
stop. Otherwise as S01 and S02 of step 10 (`runs/py/explore7.txt`).

| run | model | final 2k mixed accuracy, seeds 1–4 | mean | long gap, seeds 1–4 | long gap, mean |
| --- | --- | --- | --- | --- | --- |
| S01 | rebuild, drop | 55.6, 83.9, 50.5, 49.2% | 59.8% | 52.0, 70.2, 64.8, 47.0% | 58.5% |
| E01 | rebuild, evict | 71.8, 62.3, 58.3, 62.8% | 63.8% | 58.8, 32.0, 54.0, 35.8% | 45.2% |
| S02 | transform, drop | 58.4, 47.6, 69.5, 53.1% | 57.2% | 46.2, 41.5, 74.8, 50.5% | 53.3% |
| E02 | transform, evict | 66.2, 54.9, 50.7, 52.2% | 56.0% | 48.2, 42.2, 46.0, 25.8% | 40.6% |

- Training is steadier. Training accuracy of every E01 seed rises to
  between 65% and 80% at the end, with dips of at most 11 points, against
  the 89% to 65% fall of S01 seed 1. No E01 seed ends below 58% on the
  mixed stream, and the mean rises by 4 points; with seed variance of
  about ±10 points, that rise is not yet clear.
- The long-gap test gets worse by 13 points in both models. In the
  1,000-token noise gap, a model that appends on noise (E01 seed 2 appends
  on every noise token) now evicts the stored values, where a full memory
  used to keep them. Eviction removes the trap but also any reason to
  avoid appending junk.
- The transform model does not gain.

## Step 13: batch 512 on the GPU, with the memory cost left on

**Design.** S01 of step 10 at batch 512 instead of 64, run on an RTX 5070
(`--device cuda`). The command lacked `--lstart 2 --lfull 3`, so unlike
S01 it had the default memory cost: λ rises from 0 at 50% of training to
0.005 at 75%. The run therefore differs from S01 in two ways, and does not
measure the batch size alone.

```
runs/py/sweep.sh G-S01-b512 --task inc-easy --steps 2000 --maxc 16 --mixmax 50 --batch 512 --lr 1e-2 --every 250 --append-bias 1 --lr-decay cosine --model rebuild --flip-bias -30 --device cuda
```

| run | final 2k mixed accuracy, seeds 1–4 | mean | memory (chunks), seeds 1–4 | long gap, mean |
| --- | --- | --- | --- | --- |
| S01 (batch 64, no memory cost) | 55.6, 83.9, 50.5, 49.2% | 59.8% | 13.7, 8.6, 14.7, 11.5 | 58.5% |
| G-S01-b512 | 39.9, 60.7, 59.6, 45.7% | 51.5% | 1.0, 4.8, 4.4, 3.4 | 55.6% |

- The memory cost shrinks memory to 1–5 chunks. Seed 1 collapses to one
  chunk and 39.9%; seeds 2 and 3 hold under 5 chunks and still reach 60%,
  which S01 reaches with 9–15 chunks.
- An update takes 0.55 s on the GPU at batch 512 (1,110 s for 2,000
  updates), as the earlier timing predicted.
- The logs are on the user's machine, not in the repository.

## Step 14: batch 512 on the GPU, without the memory cost

**Design.** S01 of step 10 at batch 512 instead of 64, on an RTX 5070; this
time with `--lstart 2 --lfull 3`, as S01, so the batch size is the only
difference.

```
runs/py/sweep.sh G-S01-b512-nocost --task inc-easy --steps 2000 --maxc 16 --mixmax 50 --batch 512 --lr 1e-2 --every 250 --append-bias 1 --lr-decay cosine --model rebuild --flip-bias -30 --lstart 2 --lfull 3 --device cuda
```

| run | batch | final 2k mixed accuracy, seeds 1–4 | mean | long gap, seeds 1–4 | long gap, mean |
| --- | --- | --- | --- | --- | --- |
| S01 | 64 | 55.6, 83.9, 50.5, 49.2% | 59.8% | 52.0, 70.2, 64.8, 47.0% | 58.5% |
| G-S01-b512-nocost | 512 | 71.1, 45.1, 78.4, 55.8% | 62.6% | 93.2, 68.0, 89.2, 59.5% | 77.5% |

- The larger batch raises the long-gap accuracy by 19 points, to 93% and
  89% on seeds 1 and 3. The mixed accuracy rises by 3 points, within seed
  variance.
- The full-memory trap of step 11 remains: seed 2 holds 15.5 of 16 chunks
  on the 2,000-token stream, appends on only 16% of noise tokens, and
  scores 45.1%.

## Step 15: eviction by keep score

**Design.** `--full-append evict-low`: an append into a full memory
overwrites the live chunk with the lowest keep score of this step's
rebuild (each model's `keep_logit`), instead of the chunk written longest
ago. Otherwise as E01 and E02 (`runs/py/explore8.txt`).

| run | model | eviction | final 2k mixed accuracy, seeds 1–4 | mean | long gap, mean |
| --- | --- | --- | --- | --- | --- |
| E01 | rebuild | oldest | 71.8, 62.3, 58.3, 62.8% | 63.8% | 45.2% |
| E03 | rebuild | lowest keep score | 36.3, 59.2, 58.4, 37.7% | 47.9% | 51.3% |
| E02 | transform | oldest | 66.2, 54.9, 50.7, 52.2% | 56.0% | 40.6% |
| E04 | transform | lowest keep score | 51.4, 62.0, 51.8, 53.6% | 54.7% | 48.3% |

- Eviction by keep score is worse than eviction by age for the rebuild
  model (−16 points) and no better for the transform model. Long gaps gain
  6–8 points against eviction by age, but stay below the 58.5% of S01,
  which does not evict.
- The failure is again on long streams: E03 seeds 1 and 4 reach 81% and
  68% training accuracy on episodes of at most 50 tokens, but 36% and 38%
  on the 2,000-token stream, where they sit at the cap 87% of the time.
- A likely cause: among the chunks a model keeps, the keep score has
  never had to rank them, and the argmin that picks the chunk to evict
  passes no gradient, so nothing trains that ranking.

## Step 16: eviction by age with the append cost

**Design.** As E01 and E02 (eviction by age), with the append cost of S03
and S04: 0.05 per append, ramped from 30% to 90% of training
(`runs/py/explore9.txt`).

| run | model | final 2k mixed accuracy, seeds 1–4 | mean | long gap, seeds 1–4 | long gap, mean |
| --- | --- | --- | --- | --- | --- |
| E01 | rebuild, no cost | 71.8, 62.3, 58.3, 62.8% | 63.8% | 58.8, 32.0, 54.0, 35.8% | 45.2% |
| E05 | rebuild, append cost | 51.4, 48.5, 70.3, 56.1% | 56.6% | 54.8, 45.2, 54.0, 50.5% | 51.1% |
| E02 | transform, no cost | 66.2, 54.9, 50.7, 52.2% | 56.0% | 48.2, 42.2, 46.0, 25.8% | 40.6% |
| E06 | transform, append cost | 53.4, 56.5, 44.3, 44.6% | 49.7% | 31.2, 44.0, 39.0, 38.5% | 38.2% |

- The append cost does stop writes on noise: in the long-gap test the E05
  seeds append on 0.4–2% of noise tokens, against up to 100% in E01. The
  long-gap accuracy still rises only 6 points, to 51%, because the cost
  also shrinks memory below what the task needs: E05 seeds 1 and 2 hold
  about 3 chunks for 4 keys.
- The cost lowers the mixed accuracy by 7 points in both models, as in
  step 10, and the late ramp breaks training of E05 seed 1 (training
  accuracy 84% at update 1,250, 59% at the end).
- Best results so far on "inc-easy": E01 for the mixed stream (63.8%,
  batch 64) and G-S01-b512-nocost for long gaps (77.5%, batch 512, no
  eviction).

## Step 17: eviction by keep score at batch 512

**Design.** E03 (rebuild, `--full-append evict-low`) at batch 512 instead
of 64, on an RTX 5070.

```
runs/py/sweep.sh G-E03-b512 --task inc-easy --steps 2000 --maxc 16 --mixmax 50 --batch 512 --lr 1e-2 --every 250 --append-bias 1 --lr-decay cosine --model rebuild --flip-bias -30 --lstart 2 --lfull 3 --full-append evict-low --device cuda
```

| run | batch | full memory | final 2k mixed accuracy, seeds 1–4 | mean | long gap, seeds 1–4 | long gap, mean |
| --- | --- | --- | --- | --- | --- | --- |
| S01 | 64 | drop | 55.6, 83.9, 50.5, 49.2% | 59.8% | 52.0, 70.2, 64.8, 47.0% | 58.5% |
| E03 | 64 | evict-low | 36.3, 59.2, 58.4, 37.7% | 47.9% | 48.2, 54.0, 57.8, 45.2% | 51.3% |
| G-S01-b512-nocost | 512 | drop | 71.1, 45.1, 78.4, 55.8% | 62.6% | 93.2, 68.0, 89.2, 59.5% | 77.5% |
| G-E03-b512 | 512 | evict-low | 49.4, 59.7, 74.7, 73.2% | 64.3% | 81.2, 68.2, 92.8, 78.0% | 80.1% |

- At batch 512, eviction by keep score gives the best means so far on
  both tests. Its lead over batch 512 without eviction (1.7 and 2.6
  points) is within seed variance; its lead over E03 at batch 64 (16 and
  29 points) is not.
- The batch size matters more than the choice of eviction: at batch 64
  eviction by keep score was the worst variant tested. A plausible reason
  is the one given in step 15: the ranking of kept chunks gets no direct
  gradient, and a larger batch averages away more of the noise in the
  indirect one.
- The weakest seed still fails with a full memory: seed 1 holds 15.3 of
  16 chunks on the 2,000-token stream and scores 49.4%.

## Step 18: where the time of an update goes

**Design.** `runs/py/time_update.py <batch> [--profile]` times training
updates of the main model's settings on the CPU with one thread, and
counts the PyTorch operations of one update with the PyTorch profiler.

```
python runs/py/time_update.py 64 --profile
python runs/py/time_update.py 512
```

| batch | forward | backward | per update |
| --- | --- | --- | --- |
| 64 | 0.12–0.13 s | 0.14–0.15 s | 0.26–0.29 s |
| 512 | 0.39–0.58 s | 0.53–0.77 s | 0.92–1.34 s |

The ranges come from two measurements on different days in the cloud
session.

- One update runs about 50,000 PyTorch operations (nested ones included)
  for episodes of 49 tokens: about 1,000 per token. Each operation works on
  tensors of a few hundred to a few thousand numbers.
- On the GPU, launching the operations costs more than computing them:
  batch 512 takes 0.55 s per update on an RTX 5070 (step 13), little more
  than the 0.48 s that batch 64 took there. A run of four seeds on the GPU
  takes about 19 minutes (1,100 s of training per seed, all four seeds at
  once).
- On a 4-core CPU, with one seed per core, a run of four seeds at batch 512
  takes about 30 to 45 minutes of training; at batch 64, about 6 minutes
  (S01 of step 10: 360 s).
