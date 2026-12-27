#!/bin/sh
# Usage: runs/py/main.sh <name> [py/train.py options ...]
# Trains the main model (the rebuild model with its current recipe, see
# README.md) for seeds 1-4 with runs/py/sweep.sh. Options given here come
# after the recipe and override it, e.g. --device cuda, or --batch 64 on a
# CPU. --lstart 2 --lfull 3 keep the memory cost at 0. Change the recipe
# here when an experiment improves on it, and record that experiment in
# EXPERIMENTS.md.
name=$1; shift
exec "$(dirname "$0")/sweep.sh" "$name" \
  --model rebuild --flip-bias -30 \
  --task inc-easy --steps 2000 --batch 512 --lr 1e-2 --lr-decay cosine \
  --maxc 16 --full-append evict-low --append-bias 1 \
  --mixmax 50 --lstart 2 --lfull 3 --every 250 \
  "$@"
