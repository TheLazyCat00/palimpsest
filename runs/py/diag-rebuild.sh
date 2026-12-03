#!/bin/sh
# Why does the rebuild model not learn? Seed 1, no penalty, 800 updates each.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
C="--model rebuild --steps 800 --batch 64 --every 100 --lstart 2 --lfull 3 --threads 1 --seed 1"
mkdir -p runs/py/running
run() { name=$1; shift; $PY py/bitmem.py $C "$@" > runs/py/running/$name.log 2>&1; mv runs/py/running/$name.log runs/py/; }
run D1-noflips      --lr 1e-2 --flip-bias -30 &
run D2-lr3e-3       --lr 3e-3 &
run D3-margins      --lr 1e-2 --keep-bias 3 --flip-bias -4 &
run D4-lr3e-3-margins --lr 3e-3 --keep-bias 3 --flip-bias -4 &
wait
for f in D1-noflips D2-lr3e-3 D3-margins D4-lr3e-3-margins; do echo "== $f"; grep -E '^step' runs/py/$f.log | cut -c1-75; grep SUMMARY runs/py/$f.log; done
