#!/bin/sh
# learning rate and batch size, no memory penalty, seed 1, one thread per run
cd "$(dirname "$0")/../.."
PY=${PY:-python}
NP="--lstart 2 --lfull 3 --threads 1 --every 100"
$PY py/bitmem.py $NP --steps 600  --batch 256 --lr 1e-2 > runs/py/L1-b256-lr1e-2.log 2>&1 &
$PY py/bitmem.py $NP --steps 1500 --batch 64  --lr 1e-2 > runs/py/L2-b64-lr1e-2.log 2>&1 &
$PY py/bitmem.py $NP --steps 1500 --batch 64  --lr 3e-2 > runs/py/L3-b64-lr3e-2.log 2>&1 &
$PY py/bitmem.py $NP --steps 1500 --batch 64  --lr 3e-3 > runs/py/L4-b64-lr3e-3.log 2>&1 &
wait
for f in runs/py/L?-*.log; do echo "$f: $(grep SUMMARY $f)"; done
