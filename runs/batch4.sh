#!/bin/sh
# smaller ES settings: how fast does each one learn?
cd "$(dirname "$0")"
./sweep.sh S1-pop64-lr05 2000 APPEND_BIAS=2 EVERY=100 POP=64 NEPS=16 LR=0.05
./sweep.sh S2-pop64-lr10 2000 APPEND_BIAS=2 EVERY=100 POP=64 NEPS=16 LR=0.1
./sweep.sh S3-pop128-lr05 2000 APPEND_BIAS=2 EVERY=100 POP=128 NEPS=16 LR=0.05
