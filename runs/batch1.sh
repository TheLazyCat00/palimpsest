#!/bin/sh
cd "$(dirname "$0")"
./run.sh A-baseline 4000
./run.sh B-early-hard 4000 LAMBDA_MAX=0.01 ALPHA_MAX=0.02 LSTART=0.25 LFULL=0.5 GAPMAX=100
