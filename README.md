# palimpsest

The goal of palimpsest is a byte-level language model whose only memory is
a variable-length list of bits that the model rewrites at every step.
`DESIGN.md` describes that target design. The code today trains the memory
models on small synthetic key-value tasks, the stage before text.
`EXPERIMENTS.md` records every experiment with its command and results.

## Start here

- **The main model is the rebuild model**, `py/bitmem/models/rebuild.py`.
  `py/train.py` trains it with gradients. The choice is provisional: the
  transform model is the preferred design, and becomes the main model if it
  catches up at batch 512 (`DESIGN.md`, [Status](DESIGN.md#status)).
- **`runs/py/main.sh` trains the main model** with its current recipe, for
  seeds 1–4.
- **The current results and the next tasks** are in `DESIGN.md`, sections
  [Status](DESIGN.md#status) and [Plan](DESIGN.md#plan).

## Contents

| path | content |
| --- | --- |
| `py/bitmem/models/rebuild.py` | **the main model** |
| `py/bitmem/models/transform.py` | an alternative model, which computes every chunk anew; it scored below the main model in 7 of 8 comparisons on "inc-easy" at batch 64, and has not run at batch 512 |
| `py/bitmem/models/prototype.py` | the baseline model; the main model extends it, and the transform model extends the main model |
| `py/bitmem/` | the rest of the PyTorch package: task, training loop, straight-through estimators |
| `py/train.py` | the training program; `--help` lists its options |
| `runs/py/main.sh` | the recipe of the main model |
| `runs/py/` | the other PyTorch run scripts, the run lists and the PyTorch logs (the batch-512 logs of steps 13, 14 and 17 are not in the repository) |
| `bitmem.c` | the first prototype, in C, trained with evolution strategies; the PyTorch code replaced it after `EXPERIMENTS.md` steps 1, 1b and 2 |
| `runs/` | the run scripts and logs of the C prototype |

## Training the main model

The RTX 50 series (Blackwell) needs PyTorch 2.7 or newer built for CUDA 12.8
or newer. Older builds install without complaint but fail on the first GPU
operation with "no kernel image is available".

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install torch numpy --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple
```

```bash
runs/py/main.sh my-run --device cuda
```

`runs/py/main.sh` writes `runs/py/my-run-s1.log` to `my-run-s4.log` and
prints one summary line per seed. Options after the run name override the
recipe. A run of four seeds takes about 19 minutes on an RTX 5070. On a
4-core CPU it takes 30 to 45 minutes, or about 6 minutes with `--batch 64`
(`EXPERIMENTS.md` step 18).
Rankings of model variants at batch 64 have not held at batch 512
(`EXPERIMENTS.md` steps 15 and 17), so decide between variants at batch
512.

## Running the C prototype

```bash
gcc -O3 -march=native -fopenmp bitmem.c -o bitmem -lm
```

```bash
./bitmem 4000
```
