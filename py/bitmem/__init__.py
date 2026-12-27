"""bitmem: a sequence model whose only memory is a list of 16-bit chunks.

Package layout:
- config: sizes of the model and the number of memory slots
- task: the key-value tasks (tokens, episodes, batches)
- ste: straight-through estimators for hard decisions
- models: the three memory models; rebuild is the main one
- train: command-line options, training loop and evaluation

runs/py/main.sh trains the main model; `python py/train.py --help` lists the
options.
"""
