"""The key-value tasks. The task "kv" is the task of bitmem.c; the main
recipe trains on "inc-easy".

K keys and NV values. SET(k, v) stores value v under key k, GET(k) asks for
the latest value of key k, and NOISE tokens carry no information. The model
is scored only on GET tokens.

The task "inc" adds INC(k), which raises the value of key k by 1 (modulo
NV). The task "inc-easy" is the same with fewer NOISE tokens and more GETs. The model must then change a remembered value instead of replacing it
with one it has just read. train.main() sets TASK from --task before it
builds a model; vocab_size() depends on it.
"""
import numpy as np
import torch

K, NV, NNOISE = 4, 4, 4
V = K * NV + K + NNOISE  # vocabulary size of the task "kv"
TASK = "kv"


def vocab_size():
    return V + (K if TASK in INC_MIX else 0)


# mixed-stream thresholds of the INC tasks: a token is a SET below the first,
# an INC below the second, a GET below the third, else NOISE
INC_MIX = {"inc": (0.10, 0.20, 0.35), "inc-easy": (0.15, 0.30, 0.60)}


def tok_set(k, v): return k * NV + v
def tok_get(k): return K * NV + k
def tok_noise(i): return K * NV + K + i
def tok_inc(k): return V + k


def is_noise(tok): return (tok >= K * NV + K) & (tok < V)


def gen_episode(rng, length, mode):
    """Return (tokens, targets); a target is the value for a GET token, else -1.

    mode 0: a mixed stream of `length` tokens.
    mode 1: 2K sets (every key, then overwrites), `length` noise tokens, K gets.
    With TASK "inc", see gen_episode_inc.
    """
    if TASK in INC_MIX:
        return gen_episode_inc(rng, length, mode)
    tok, tgt = [], []
    val = [0] * K
    isset = [False] * K
    if mode == 0:
        for _ in range(length):
            u = rng.random()
            if u < 0.15:
                k, v = rng.integers(K), rng.integers(NV)
                val[k], isset[k] = v, True
                tok.append(tok_set(k, v)); tgt.append(-1)
            elif u < 0.30 and any(isset):
                k = rng.choice([i for i in range(K) if isset[i]])
                tok.append(tok_get(k)); tgt.append(val[k])
            else:
                tok.append(tok_noise(rng.integers(NNOISE))); tgt.append(-1)
    else:
        for i in range(2 * K):
            k = i if i < K else rng.integers(K)
            v = rng.integers(NV)
            val[k] = v
            tok.append(tok_set(k, v)); tgt.append(-1)
        for _ in range(length):
            tok.append(tok_noise(rng.integers(NNOISE))); tgt.append(-1)
        for k in range(K):
            tok.append(tok_get(k)); tgt.append(val[k])
    return tok, tgt


def gen_episode_inc(rng, length, mode):
    """The task "inc": like gen_episode, with INC tokens.

    mode 0: a mixed stream; each token is a SET, an INC of a set key, a GET
    of a set key, or NOISE, in the proportions INC_MIX[TASK] sets: 10%, 10%,
    15% and 65% for "inc"; 15%, 15%, 30% and 40% for "inc-easy".
    mode 1: K sets, then 2K tokens that each set or increment a random key,
    `length` noise tokens, K gets.
    """
    tok, tgt = [], []
    val = [0] * K
    isset = [False] * K
    if mode == 0:
        p_set, p_inc, p_get = INC_MIX[TASK]
        for _ in range(length):
            u = rng.random()
            if u < p_set:
                k, v = rng.integers(K), rng.integers(NV)
                val[k], isset[k] = v, True
                tok.append(tok_set(k, v)); tgt.append(-1)
            elif u < p_inc and any(isset):
                k = rng.choice([i for i in range(K) if isset[i]])
                val[k] = (val[k] + 1) % NV
                tok.append(tok_inc(k)); tgt.append(-1)
            elif u < p_get and any(isset):
                k = rng.choice([i for i in range(K) if isset[i]])
                tok.append(tok_get(k)); tgt.append(val[k])
            else:
                tok.append(tok_noise(rng.integers(NNOISE))); tgt.append(-1)
    else:
        for k in range(K):
            v = rng.integers(NV)
            val[k] = v
            tok.append(tok_set(k, v)); tgt.append(-1)
        for _ in range(2 * K):
            k = rng.integers(K)
            if rng.random() < 0.5:
                val[k] = rng.integers(NV)
                tok.append(tok_set(k, val[k])); tgt.append(-1)
            else:
                val[k] = (val[k] + 1) % NV
                tok.append(tok_inc(k)); tgt.append(-1)
        for _ in range(length):
            tok.append(tok_noise(rng.integers(NNOISE))); tgt.append(-1)
        for k in range(K):
            tok.append(tok_get(k)); tgt.append(val[k])
    return tok, tgt


def make_batch(episodes, device):
    """Pad episodes to one length. Returns tok [N,T], tgt [N,T], valid [N,T]."""
    n, t = len(episodes), max(len(e[0]) for e in episodes)
    tok = np.full((n, t), tok_noise(0), dtype=np.int64)
    tgt = np.full((n, t), -1, dtype=np.int64)
    valid = np.zeros((n, t), dtype=np.float32)
    for i, (et, eg) in enumerate(episodes):
        tok[i, :len(et)] = et
        tgt[i, :len(eg)] = eg
        valid[i, :len(et)] = 1
    return (torch.from_numpy(tok).to(device), torch.from_numpy(tgt).to(device),
            torch.from_numpy(valid).to(device))
