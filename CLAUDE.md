# bitmem — recurrent model with a self-managed bit-list memory

- Target design (byte-level model, rebuild step, training, open questions):
  `DESIGN.md`. Read it before changing the model.
- Every experiment, with its command and results: `EXPERIMENTS.md`. Add a
  section for each new experiment and commit it with the code.
- `runs/run.sh` trains one run, `runs/sweep.sh` trains seeds 1–4 in
  parallel; the environment switches are listed in `EXPERIMENTS.md`.

## Idea (the `bitmem.c` prototype)
A sequence model with no fixed context window. Its only persistent state is a
variable-length list of bit-packed chunks (`uint16_t`). Each step the model:
1. READ: attends over the chunks with a query from the current token
2. PREDICT: small MLP on [token embedding; read vector]
3. KEEP: hard keep/delete decision per chunk (bilinear: chunk bits x token query)
4. APPEND: optionally writes one new 16-bit chunk (gate + bits from [token; read])

No hidden vector survives between steps; everything remembered must be written
as bits. Goal: memory size that grows only when something worth remembering
happens (bounded/lossy by design; perfect recall is not the goal).

Origin: arithmetic coding / "compression = prediction" → bounded lossy
re-compression of state → learned discrete memory.

## Training
All decisions are hard, so it trains with evolution strategies (antithetic
sampling, centered ranks, Adam), parallelised with OpenMP. No backprop.
Fitness = mean log p(correct) on GET tokens − LAMBDA · mean chunk count.
LAMBDA is 0 for the first half of training, then ramps to 0.005.

Build/run: `gcc -O3 -march=native -fopenmp bitmem.c -o bitmem -lm && ./bitmem 4000`

## Task
Key-value store: K=4 keys, NV=4 values. SET(k,v) tokens, GET(k) queries
(latest value), NOISE tokens. Mode 0 = mixed stream, mode 1 = set all keys,
long noise gap, then query all.

## Results so far (4000 gens, ~18 min on 2 cores, trained on len <= 80)
- mixed len 100: 96% acc; mixed len 10k: 75%
- long gap 1k / 100k: ~96%; 1M: 85% (chance 25%)
- PROBLEM: memory is not minimal. It appends near-duplicate junk chunks on
  noise tokens and relies on the MAXC=64 cap. It learned to garbage-collect
  junk on GET tokens (emergent), but not to avoid writing junk.

Earlier failure worth remembering: with the append gate/bits computed from the
hidden h, plus a penalty from the start, memory collapsed to ~1 chunk and
nothing was learned. Moving the write path to read [token; read] directly fixed
learning.

## Next steps
The plan is in `DESIGN.md` (section "Plan"). Results after these notes were
written, including the finding that the initial append gate decides between
collapse and learning, are in `EXPERIMENTS.md`.

## Owner preferences
Manuel: self-taught developer, likes understanding systems structurally and
working hands-on; chose C for speed and direct bit-level control.
