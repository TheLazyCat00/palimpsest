"""The three memory models.

- Prototype: each chunk is kept or deleted on its own bits and the token.
- Rebuild: each chunk also attends over the other chunks before its keep
  decision, and may flip bits (flips stay off unless the flip bias allows them).
- Transform: the model computes every chunk of the new state: new bits for
  each chunk plus an `exists` decision.

All three read, predict and append the same way; they differ only in
`rebuild`, the stage that turns the old chunks into the new ones.
"""
from .prototype import Prototype
from .rebuild import Rebuild
from .transform import Transform

MODELS = {"prototype": Prototype, "rebuild": Rebuild, "transform": Transform}
