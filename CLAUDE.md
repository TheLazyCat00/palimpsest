# palimpsest — notes for agents

- Which model is the main one, how to train it, and what to work on next:
  `README.md` ("Start here") and `DESIGN.md` ("Status", "Plan"). Read both
  before changing a model.
- Every experiment, with its command and results: `EXPERIMENTS.md`. Add a
  section for each new experiment and commit it with the code.
- When an experiment improves the main recipe, change `runs/py/main.sh` and
  the "Status" section of `DESIGN.md` in the same commit.

## Running experiments in a cloud session

- The session has no GPU. The user runs GPU jobs on their own machine and
  pastes the summary lines; give them a `runs/py/sweep.sh` or
  `runs/py/main.sh` command with `--device cuda`.
- `runs/py/explore.sh <list>` runs one `runs/py/sweep.sh` per line of the
  list and commits each finished run. A line holds a run name and its
  options, spelled out in full: the script reads a line such as
  `F="..."` as a run named `F="...`.
- Never edit a Python file or script while a running sweep imports or runs
  it; develop in a git worktree and merge after the sweep.
- A background command stops after 30 minutes unless it sets a longer
  timeout; give sweeps two hours.

## Owner preferences
Manuel: self-taught developer, likes understanding systems structurally and
working hands-on; chose C for speed and direct bit-level control.
