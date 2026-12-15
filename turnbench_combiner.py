"""The end-of-turn combiner of the TurnBench entry: a small linear layer over the released model's per-frame outputs for both channels.
It is used for two-channel scoring only; the live runtime hears the user and does not run it. NumPy only.

Inputs for one conversation, at 50 frames a second:
  ch0, ch1  [T, 8] the model's outputs when each speaker is scored with the other's audio, columns as COLS
  vad       [T, 2] voice-activity probability of each speaker (Silero, held over each 32 ms step)
Frame i is computed from frames 0..i only. Weights: turnbench_combiner.json, fitted on our held-out conversations, never on TurnBench.
"""
import json
from pathlib import Path

import numpy as np

COLS = ("br_eot", "br_int", "eot_now", "eot_floor", "int_floor", "int_cut", "int_prior", "eot_future")
FPS = 50
W = {k: np.array(v, np.float64) if isinstance(v, list) else v for k, v in json.loads(Path(__file__).with_name("turnbench_combiner.json").read_text()).items()}


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _base(x):
    """(end-of-turn logit, interruption logit) before the combiner"""
    return _logit(x[:, 0]) + 0.78 * (_logit(x[:, 7]) + 0.27), _logit(x[:, 4])


def _trailing(v, n):
    """mean and max over the last n frames (fewer at the start)"""
    c = np.r_[0.0, np.cumsum(v)]; i = np.arange(1, len(v) + 1); lo = np.maximum(i - n, 0)
    pad = np.r_[np.full(n - 1, v[0]), v]
    return (c[i] - c[lo]) / (i - lo), np.lib.stride_tricks.sliding_window_view(pad, n).max(1)


def _since(flag):
    i = np.arange(len(flag)); last = np.maximum.accumulate(np.where(flag, i, -10 ** 6))
    return np.minimum(i - last, 30 * FPS)


def _voice(p):
    vad = [p] + [_trailing(p, int(s * FPS))[0] for s in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)] + [_trailing(p, int(s * FPS))[1] for s in (0.25, 0.5)]
    voiced = p >= 0.5
    held = _trailing(voiced.astype(float), int(0.2 * FPS))[1] > 0          # gaps under 0.2 s do not end a stretch
    timing = [np.log1p(_since(~held) / FPS) * held, np.log1p(_since(voiced) / FPS), _trailing(voiced.astype(float), 10 * FPS)[0],
              _trailing(voiced.astype(float), 30 * FPS)[0]]
    return np.stack(vad, 1).astype(np.float32), np.stack(timing, 1).astype(np.float32)


def end_of_turn(ch0, ch1, vad):
    """-> [probability of speaker 1's turn having ended, of speaker 2's] per frame"""
    chs = [np.asarray(ch0), np.asarray(ch1)]
    T = min(len(chs[0]), len(chs[1]), len(vad))
    tr = [_voice(vad[:T, c]) for c in (0, 1)]
    bs = [_base(chs[c][:T]) for c in (0, 1)]
    z = [_logit(np.asarray(chs[c][:T], np.float64)) for c in (0, 1)]
    t = np.arange(T)
    res = []
    for c in (0, 1):
        o = 1 - c
        base = bs[c][0].astype(np.float32)
        lag = [z[c][np.maximum(t - int(s * FPS), 0)][:, [0, 1, 4, 7]] - z[c][:, [0, 1, 4, 7]] for s in (0.1, 0.2, 0.5)]
        mean = np.cumsum(bs[c][0]) / (t + 1)
        parts = [base[:, None], np.c_[tr[c][0], tr[o][0]], np.c_[tr[c][1], tr[o][1]],
                 np.c_[lag[0], lag[1], lag[2], mean, bs[c][0] - mean], np.c_[z[o], bs[o][0], bs[o][1]]]
        x = np.concatenate([np.asarray(p, np.float32) for p in parts], 1)
        score = ((x - W["mu"].astype(np.float32)) / W["sd"].astype(np.float32)) @ W["coef"] + W["intercept"]
        res.append(1 / (1 + np.exp(-score)))
    return res
