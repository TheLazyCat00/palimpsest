#!/bin/sh
# Usage: runs/py/sweep.sh <name> [bitmem.py options ...]
# Trains seeds 1-4 in parallel, one thread each, then prints their SUMMARY lines.
name=$1; shift
cd "$(dirname "$0")/../.."
PY=${PY:-python}
for seed in 1 2 3 4; do
  $PY py/bitmem.py --threads 1 --seed $seed "$@" > runs/py/$name-s$seed.log 2>&1 &
done
wait
echo "== $name $*"
for seed in 1 2 3 4; do printf "seed %s: " $seed; grep SUMMARY runs/py/$name-s$seed.log | sed 's/SUMMARY //'; done
