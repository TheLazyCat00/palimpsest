# palimpsest

A byte-level language model whose only memory is a variable-length list of
bits that the model rewrites at every step. `DESIGN.md` describes the
design, and `EXPERIMENTS.md` records every experiment with its command and
results.

## Contents

| path | content |
| --- | --- |
| `bitmem.c` | prototype trained with evolution strategies, key-value task |
| `py/bitmem.py` | the same prototype trained with gradients (PyTorch) |
| `runs/` | run scripts and the log of every run |

## Running the C prototype

```bash
gcc -O3 -march=native -fopenmp bitmem.c -o bitmem -lm
```

```bash
./bitmem 4000
```

## Running the PyTorch version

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
.venv/bin/python py/bitmem.py --device cuda
```

`python py/bitmem.py --help` lists the training options.
