"""The three memory models. Rebuild is the main model for now (DESIGN.md,
"Status", explains why the choice is provisional); runs/py/main.sh holds its
recipe.

- Rebuild (main): each chunk attends over the other chunks before its keep
  decision, and may flip bits (the main recipe turns flips off with
  --flip-bias -30).
- Transform (alternative): the model computes every chunk of the new state:
  new bits for each chunk plus an `exists` decision.
- Prototype (baseline): each chunk is kept or deleted on its own bits and
  the token. Rebuild extends this class, and Transform extends Rebuild.

All three read, predict and append the same way; they differ only in
`rebuild`, the stage that turns the old chunks into the new ones.
"""
from .prototype import Prototype
from .rebuild import Rebuild
from .transform import Transform

MODELS = {"prototype": Prototype, "rebuild": Rebuild, "transform": Transform}
