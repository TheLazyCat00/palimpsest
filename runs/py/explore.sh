#!/bin/sh
# Usage: runs/py/explore.sh <list file>
# Runs runs/py/sweep.sh once per line of the list file. A line holds a run
# name and its py/train.py options; lines starting with # are skipped. A
# configuration whose four logs already exist is skipped, so the script can
# resume after a restart. After each configuration it commits the logs,
# pushes them to the current branch, and appends the sweep's output to runs/py/<list name>.out.
cd "$(dirname "$0")/../.."
list=$1
out=runs/py/$(basename "$list" .txt).out
grep -v '^#' "$list" | grep -v '^ *$' > runs/py/running/explore-list.$$
while read -r name opts; do
  [ -f runs/py/$name-s4.log ] && [ -f runs/py/$name-s1.log ] && continue
  runs/py/sweep.sh $name $opts >> $out
  git add runs/py/$name-s*.log $out
  git commit -qm "Explore: $name

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Q63TQjveeZaSNGToPrjspX" && git push -q origin HEAD
done < runs/py/running/explore-list.$$
rm runs/py/running/explore-list.$$
