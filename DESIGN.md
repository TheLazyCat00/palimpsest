# bitmem design

bitmem is a byte-level language model whose only memory is a variable-length
list of bits. The memory grows when the input contains something worth
remembering and shrinks when the model discards what no longer matters, so
the model has no fixed context window.

This document describes the target design. `bitmem.c` holds an earlier
prototype that tests the memory mechanics on a key-value task; the section
[Status](#status) describes how the two relate.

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
chunks has no fixed limit; an implementation may impose a cap as a safety
measure, and training should never rely on reaching it.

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
     **delete** it. A kept chunk can also be **modified**: the model outputs
     a 16-bit flip mask and the new chunk is the old chunk XOR the mask. The
     default output is an all-zero mask, so a chunk the model leaves alone
     is copied exactly.
   - Finally, the model may **append** one new chunk, whose bits come from
     `[e; r]`.

The rebuild therefore rewrites every chunk on every step, while copying stays
the cheapest action. Facts that nothing touches survive any number of steps
without error, which is what long-range memory requires.

## Training

The model trains by **next-byte prediction**. At every step, the training
loss includes −log p of the actual next symbol: the next byte of the stream,
or `END` at the end of a message. Every byte of the training text therefore
provides a learning signal, whether the user or the model produced it.

The loss adds a **memory cost**: a constant λ times the number of bits held
in the state, averaged over steps. This cost is the size side of the
trade-off; the prediction loss is the quality side. The model learns to keep
a bit only when that bit improves its predictions by more than λ. An
alternative cost counts the bits needed to encode the state under a learned
model, so that predictable chunks cost less than surprising ones.

Training uses **gradients**. The forward pass makes hard decisions (real
bits, real deletions, real appends). The backward pass treats each hard
decision as its underlying probability, the straight-through estimator, so
gradients flow through them. Training on long texts unrolls the loop over a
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

**Rebuild with copy as the default.** The model rewrites the whole state
every step, but its default output for a chunk is that same chunk. A design
that regenerates the state from scratch would have to reproduce every
remembered fact correctly on every step; over a million steps, even a tiny
per-step error rate destroys every fact.

## Status

`bitmem.c` is a prototype of the memory mechanics:

- It reads one token per step from a 24-token key-value task, not bytes.
- Its rebuild stage has keep/delete and append, but no flip masks and no
  attention between chunks.
- It predicts one of 4 values and scores the prediction only on query
  tokens.
- It trains with evolution strategies rather than gradients.

`EXPERIMENTS.md` records its results. Those experiments found that
evolution strategies need a population of about 256 to learn the task, which
makes each experiment slow, and that training often either stops writing
altogether or fills the memory with junk.

## Open questions

- **Language:** C with a hand-written backward pass, or Python with PyTorch
  for the design phase.
- **Gradients through deletion:** a deleted chunk disappears, so no later
  step can report that keeping it would have helped. One option keeps
  deleted chunks in training for a short window with weight 0, so the keep
  decision still receives a gradient.
- **Growth per step:** whether one append per step is enough, or whether
  each chunk should also be able to split in two.
- **Chunk order:** whether attention should see each chunk's position in
  the list, or treat the chunks as an unordered set.
- **The memory cost:** a flat cost per bit, or the coded size of the state.

## Plan

1. Train the `bitmem.c` prototype with gradients on the key-value task, to
   check that gradients through hard bit decisions learn the task, and
   whether they avoid the collapse and junk problems found with evolution
   strategies.
2. Implement the rebuild stage described above (flip masks, attention
   between chunks) and compare it with step 1 on the same task.
3. Move to next-byte prediction on a small text, with the source bit and
   `END`, and track how the memory size develops over a long text.
