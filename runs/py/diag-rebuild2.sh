#!/bin/sh
# Which new part of the rebuild model hurts learning? Seed 1, no penalty, 400 updates.
cd "$(dirname "$0")/../.."
PY=${PY:-python}
C="--model rebuild --steps 400 --batch 64 --lr 1e-2 --every 100 --lstart 2 --lfull 3 --threads 1 --seed 1"
mkdir -p runs/py/running
run() { name=$1; shift; $PY py/bitmem.py $C "$@" > runs/py/running/$name.log 2>&1; mv runs/py/running/$name.log runs/py/; }
run E1-noflips-noctx    --flip-bias -30 --no-keep-context &
run E2-flips-noctx      --no-keep-context &
run E3-noflips-ctx      --flip-bias -30 &
run E4-slow-new         --new-lr-scale 0.1 &
wait
for f in E1-noflips-noctx E2-flips-noctx E3-noflips-ctx E4-slow-new; do echo "== $f"; grep -E '^step' runs/py/$f.log | cut -c1-70; grep SUMMARY runs/py/$f.log; done
