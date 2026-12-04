"""bitmem: a sequence model whose only memory is a list of 16-bit chunks.

Package layout:
- config: sizes of the model and the number of memory slots
- task: the key-value task (tokens, episodes, batches)
- ste: straight-through estimators for hard decisions
- models: the three memory models (prototype, rebuild, transform)
- train: command-line options, training loop and evaluation

Run `python py/train.py --help` from the repository root.
"""
