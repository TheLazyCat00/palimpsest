"""Sizes shared by all models.

MAXC is the number of memory slots, the largest memory a model can hold.
train.main() sets it from --maxc before it builds a model; the models read
config.MAXC at run time, never a copy taken at import.
"""
D = 16     # token embedding size
B = 16     # bits per memory chunk
H = 32     # hidden units of the prediction network
H2 = 32    # hidden units of the per-chunk networks (rebuild, transform)
MAXC = 64  # memory slots
FULL_APPEND = "drop"   # append into a full memory: "drop", "evict" or "evict-low" (train.main sets it)
