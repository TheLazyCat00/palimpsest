# bitmem experiment log

This log records each training change to bitmem, the command that measured
it, and the results. Every run is reproducible: the program seeds its RNG
with a constant, and each antithetic pair evaluates the same episodes
whatever thread runs it.

## How to run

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
