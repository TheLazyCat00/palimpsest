# bitmem design

bitmem is a byte-level language model whose only memory is a variable-length
list of bits. The memory grows when the input contains something worth
remembering and shrinks when the model discards what no longer matters, so
the model has no fixed context window.

This document describes the target design. The section [Status](#status)
describes how much of it the code implements and which model is the main
one, and the section [Plan](#plan) lists the next tasks.

## The loop

The model runs one step per byte. Each step takes three inputs and produces
two outputs:

```
(prediction_t, state_{t+1}) = model(state_t, byte_t, source_t)
```

- `state_t` is the memory: a list of 16-bit chunks.
- `byte_t` is one byte of UTF-8 text, or of any other data.
- `source_t` is one bit that marks who produced `byte_t`: the user (0) or
  the model itself (1).
- `prediction_t` is a probability distribution over 257 symbols: the 256
  byte values and one symbol, `END`, that marks the end of a message.
- `state_{t+1}` is the rebuilt memory.

Nothing else survives between steps. The model may compute intermediate
vectors within a step, but it discards them when the step ends; everything
the model wants to remember must be written into the state as bits.

## A conversation

1. **The user speaks.** The model reads the user's message one byte at a
   time with `source = 0`. It still produces a prediction at every step, and
   training scores those predictions, but at run time only the new state
   matters.
2. **The model answers.** The model samples a symbol from its prediction. If
   the symbol is a byte, that byte becomes the next input with `source = 1`,
   and the model continues.
3. **The model stops** when it samples `END`. Control then returns to the
   user, whose next message continues the same stream on the same state.

The user's messages and the model's answers share one stream. The source bit
lets the model distinguish "the user wrote X" from "I wrote X", and the
model's memory decides what to keep about either.

## The state

The state is an ordered list of chunks. Each chunk holds 16 bits, stored
bit-packed in a `uint16_t`. An empty list is a valid state. The number of
chunks has no fixed limit in the design. An implementation caps it; when
the memory is full, an append replaces the chunk with the lowest keep score
(see [One step](#one-step)).

Inside a step, the model expands each chunk into a vector of 16 values, +1
for a set bit and −1 for a clear bit, so that the bits can enter dot
products.

## One step

A step runs four stages in order.

1. **Embed.** The model looks up a vector for `byte_t` and adds a vector for
   `source_t`. The result is the token vector `e`.
2. **Read.** A query computed from `e` attends over all chunks and produces a
   read vector `r`, the attention-weighted sum of the chunks' ±1 vectors.
3. **Predict.** A small network on `[e; r]` produces 257 logits, one per
   symbol, and a softmax turns them into `prediction_t`.
4. **Rebuild.** The model computes the new state from the old one:
   - Each existing chunk first attends over the other chunks and `e`, so its
     update can depend on the rest of the memory.
   - For each chunk, the model then decides whether to **keep** or
     **delete** it. A kept chunk is copied exactly.
   - Finally, the model may **append** one new chunk, whose bits come from
     `[e; r]`. The new chunk takes a free slot; if every slot holds a live
     chunk, it replaces the chunk with the lowest keep score of this step.

The rebuild therefore decides about every chunk on every step, and a kept
chunk keeps every bit. Facts that the model keeps survive any number of
steps without error, which is what long-range memory requires. A changed
fact is a delete plus an append.

## Training

The model trains by **next-byte prediction**. At every step, the training
loss includes −log p of the actual next symbol: the next byte of the stream,
or `END` at the end of a message. Every byte of the training text therefore
provides a learning signal, whether the user or the model produced it.

The loss can add a **memory cost**: a constant λ times the number of bits
held in the state, averaged over steps. This cost is the size side of the
trade-off; the prediction loss is the quality side. The model learns to keep
a bit only when that bit improves its predictions by more than λ. An
alternative cost counts the bits needed to encode the state under a learned
model, so that predictable chunks cost less than surprising ones.

Training uses **gradients**. The forward pass makes hard decisions (real
bits, real deletions, real appends). The backward pass treats each hard
decision as its underlying probability, the straight-through estimator, so
gradients flow through them. A deleted chunk stays in its slot with weight 0
until an append reuses the slot, so later reads still pass a gradient to the
decision that deleted it. Training on long texts unrolls the loop over a
window of steps and backpropagates within that window (truncated
backpropagation through time).

## Design decisions

**One model, not separate decision and compression models.** Both jobs
depend on the same bit format: the rebuild stage writes bits that the
prediction stage reads. Two separately trained models would have to agree on
a format neither of them owns. One model learns the format once and shares
the reading stage between both outputs. Two models trained jointly amount to
one model with two output heads, so the single model loses nothing.

**User input enters one byte at a time.** The same step function reads the
user's bytes and the model's own bytes. A separate model that compresses a
whole message into a state would need an internal loop or attention over the
message, which amounts to the same step function. Reading byte by byte also
lets training score predictions on the user's text, which supplies most of
the training signal.

**Bytes, not bits or characters.** Bytes keep the model general: any file is
a sequence of bytes, and UTF-8 text needs no special handling. A bit-level
model would need 8 times as many steps for the same text, so every fact would
have to survive 8 times as many rebuilds, and the model would first have to
learn where bytes begin and end. A character-level model would need either
the full Unicode set, over 150,000 outputs, or an alphabet tied to one
dataset.

**A list of chunks, not a single number.** The design grew out of a loop
whose state is one real number in [0, 1]: a model maps the number to a
decision and a new number, the same loop as above. A floating-point number
holds at most 53 bits, so its size is fixed, and a learned smooth update
cannot preserve deep digits exactly while changing others. A list of bits
makes the memory size explicit and variable, and keeps separate facts in
separate chunks, so the model can change one fact without disturbing
another.

**Rebuild with copy as the default.** The model decides about the whole
state every step, but its output for a kept chunk is that same chunk. A design
that regenerates the state from scratch would have to reproduce every
remembered fact correctly on every step; over a million steps, even a tiny
per-step error rate destroys every fact.

## Status

The code is the PyTorch package in `py/bitmem/`, trained by `py/train.py`.
It implements the step above on a key-value task rather than on bytes:

- One step reads one token of the task "inc-easy" (`py/bitmem/task.py`):
  SET(k, v) stores a value, INC(k) raises it by 1, GET(k) asks for it, and
  NOISE tokens carry nothing. The task has no source bit and no `END`.
- The model predicts one of 4 values, and the loss scores only GET tokens.
- The memory has 16 slots.
- The main recipe trains without a memory cost. On "inc-easy", every cost
  tried so far lowered accuracy (`EXPERIMENTS.md` steps 10, 13 and 16). On
  the plain key-value task, an append cost gave the cleanest memories
  found, but only on some seeds (steps 6 and 8).

**The main model is the rebuild model** (`py/bitmem/models/rebuild.py`).
This choice is provisional. The transform model, which computes the new
state instead of editing the old one, is the preferred design, and the
rebuild model is main only because it scored higher so far. The open
question "Transform at batch 512" below decides between the two.
`runs/py/main.sh` holds its recipe: batch 512, 2,000 updates, learning rate
1e-2 with a cosine decay, and eviction by keep score in a full memory. Its
best run (`EXPERIMENTS.md` step 17) scores, as the mean of 4 seeds:

| test | accuracy | chance |
| --- | --- | --- |
| mixed stream of 2,000 tokens | 64.3% | 25% |
| 1,000-token noise gap | 80.1% | 25% |

The same recipe without eviction scores 62.6% and 77.5% (step 14); that
difference is within seed variance, so the choice of eviction rule is still
open. The weakest seed scores 49.4% on the mixed stream: it holds 15.3 of
16 chunks on average and fails with a full memory. Seeds differ by about ±10 points, so a
comparison needs 4 seeds or more.

Two other models share the same read, predict and append stages:

- The **prototype** model (`py/bitmem/models/prototype.py`) decides keep or
  delete from each chunk's own bits and the token alone. It is the baseline
  and the base class of the rebuild model; the transform model extends
  the rebuild model.
- The **transform** model (`py/bitmem/models/transform.py`) computes every
  chunk of the new state anew: new bits from the old bits plus a learned
  correction, and an `exists` decision. It scored below the rebuild model
  in 7 of 8 comparisons on "inc-easy" at batch 64 (steps 9 to 16), and has
  not run at batch 512.

`bitmem.c` is the first prototype, in C, trained with evolution strategies.
`EXPERIMENTS.md` steps 1, 1b and 2 record its results; the PyTorch code
replaced it from step 3 on.

## Open questions

- **The eviction rule:** whether eviction by keep score beats eviction of
  the oldest chunk (`--full-append evict`) at batch 512.
- **Transform at batch 512:** whether the transform model catches up with
  the rebuild model at the batch size the rebuild model needs. If it does,
  the transform model becomes the main model.
- **Growth per step:** whether one append per step is enough, or whether
  each chunk should also be able to split in two.
- **Chunk order:** whether attention should see each chunk's position in
  the list, or treat the chunks as an unordered set.
- **The memory cost:** a flat cost per bit, or the coded size of the state,
  and how to apply either one without the loss of accuracy found so far.

## Plan

1. **Make training faster.** One update runs about 50,000 small PyTorch
   operations, so the GPU waits on Python, and a run of four seeds takes
   about 19 minutes (`EXPERIMENTS.md` step 18). Recording one update as a CUDA graph and replaying it
   should cut that several times.
2. **Settle the open questions on the key-value task:** the eviction rule,
   and the transform model at batch 512. Then fix the recipe in
   `runs/py/main.sh`.
3. **Move to next-byte prediction** on a small text, with the source bit
   and `END`, and track how the memory size develops over a long text.
