#!/bin/sh
# three more seeds of each step-1 setting
cd "$(dirname "$0")"
for seed in 1 2 3; do
  ./run.sh A-baseline-s$seed 4000 SEED=$seed
  ./run.sh B-early-hard-s$seed 4000 SEED=$seed LAMBDA_MAX=0.01 ALPHA_MAX=0.02 LSTART=0.25 LFULL=0.5 GAPMAX=100
done
