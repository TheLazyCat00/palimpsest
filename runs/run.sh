#!/bin/sh
# The C prototype (bitmem.c). The PyTorch scripts are in runs/py/.
# Usage: runs/run.sh <name> <gens> [VAR=value ...]  -> runs/<name>.log, runs/<name>.weights
name=$1; gens=$2; shift 2
cd "$(dirname "$0")/.."
env "$@" WEIGHTS=runs/$name.weights ./bitmem "$gens" > runs/$name.log 2>&1
