#!/bin/sh
# The C prototype (bitmem.c). The PyTorch scripts are in runs/py/.
# Usage: runs/sweep.sh <name> <gens> [VAR=value ...]
# Trains seeds 1-4 in parallel (one thread each) with EVAL=quick, then prints
# one table row per seed from the SUMMARY lines.
name=$1; gens=$2; shift 2
cd "$(dirname "$0")"
for seed in 1 2 3 4; do
  OMP_NUM_THREADS=1 ./run.sh $name-s$seed $gens EVAL=quick SEED=$seed "$@" &
done
wait
echo "== $name ($gens gens) $*"
for seed in 1 2 3 4; do
  printf "seed %s: " $seed; grep SUMMARY $name-s$seed.log | sed 's/SUMMARY //'
done
