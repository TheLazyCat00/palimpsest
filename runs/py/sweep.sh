#!/bin/sh
# Usage: runs/py/sweep.sh <name> [py/train.py options ...]
# Trains seeds 1-4 in parallel, one thread each, then prints their SUMMARY lines.
name=$1; shift
cd "$(dirname "$0")/../.."
# PY defaults to a virtual environment with PyTorch, if there is one: the
# repository's .venv (see README.md), or the one of the cloud sessions
[ -x .venv/bin/python ] && : ${PY:=.venv/bin/python}
[ -x /home/user/.venv-pt/bin/python ] && : ${PY:=/home/user/.venv-pt/bin/python}
PY=${PY:-python}
# logs grow in runs/py/running/ (ignored by git) and move to runs/py/ when done
mkdir -p runs/py/running
for seed in 1 2 3 4; do
  ( $PY py/train.py --threads 1 --seed $seed "$@" > runs/py/running/$name-s$seed.log 2>&1
    mv runs/py/running/$name-s$seed.log runs/py/ ) &
done
wait
echo "== $name $*"
for seed in 1 2 3 4; do printf "seed %s: " $seed; grep SUMMARY runs/py/$name-s$seed.log | sed 's/SUMMARY //'; done
