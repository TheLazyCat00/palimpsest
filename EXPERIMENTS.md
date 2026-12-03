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
