#!/bin/sh
# step-1 settings again, with the append gate starting open (APPEND_BIAS=2)
cd "$(dirname "$0")"
for seed in 1 2 3 4; do
  ./run.sh A-open-s$seed 4000 SEED=$seed APPEND_BIAS=2
  ./run.sh B-open-s$seed 4000 SEED=$seed APPEND_BIAS=2 LAMBDA_MAX=0.01 ALPHA_MAX=0.02 LSTART=0.25 LFULL=0.5 GAPMAX=100
done
