"""VesperVocalization reader: turns the head's per-word whisper scores into what an application wants, at one of three granularities.

  reader = VocalizationReader.from_package("vespervocalization_int8.pt")
  reader.read(word_logits, words, granularity="segment")

  granularity   returns                                                         use it for
  "word"        one entry per word: whisper_score (0..1) + raw yes/no           analysis, per-word UI, your own smoothing; most detail, jitters on short words
  "segment"     runs of consecutive words with one label each (default)         captions, TTS/voice mirroring, anything that should not flicker
  "utterance"   one label for the whole utterance + the whispered share         routing, logging, "was this whispered?" as a single flag

Inputs: `word_logits` are the head's confirmed per-word logits (attention-pooled frame scores, see `pool_word_logits`), `words` is a list of
{"text", "start", "end"} in seconds from the ASR's own word timing. Everything is causal-friendly: `segment` decisions only look at the run a word belongs to.

"segment" is the head's validated decision rule, not a new filter: consecutive candidate words form a run, and a run is whispered only if its mean
logit clears a bar that depends on its length (short runs need more evidence, thresholds tuned on validation: 1 word 5.0, 2-3 words 3.75, 4+ words 2.75).
So a lone weak spike does not flip the label (a single word needs logit > 5.0, 1.8x the bar for a 4+ word run), while a sustained whisper does. "utterance" reuses the segment result: whispered if more than half of the
spoken time is inside whispered segments, and `whispered_share` says how decisive that was.
Never changes the turn commit; it is an independent output of the same encoder pass.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import math

import numpy as np

GRANULARITIES = ("word", "segment", "utterance")


@dataclass
class WordReading:
    text: str
    start: float
    end: float
    whisper_score: float        # sigmoid(word logit); 0.5 = on the fence
    whispered: bool             # raw: logit above the loosest bar, no smoothing


@dataclass
class Segment:
    start: float
    end: float
    label: str                  # "whispered" | "normal"
    whisper_score: float        # sigmoid of the segment's mean word logit
    n_words: int
    text: str


@dataclass
class Utterance:
    label: str                  # "whispered" | "normal"
    whispered_share: float      # fraction of spoken time inside whispered segments (0..1)
    whisper_score: float        # duration-weighted mean word score
    n_words: int


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _runs(logits, base):
    """consecutive words whose logit clears `base` -> list of (i, j) half-open index ranges"""
    out, i, n = [], 0, len(logits)
    while i < n:
        if logits[i] <= base:
            i += 1
            continue
        j = i
        while j < n and logits[j] > base:
            j += 1
        out.append((i, j))
        i = j
    return out


def whispered_words(logits, thresholds):
    """the head's trained span rule -> bool per word: candidate runs are whispered only if their mean logit clears the bar for their length"""
    logits = np.asarray(logits, dtype=np.float64)
    pred = np.zeros(len(logits), bool)
    top = max(thresholds)
    base = min(thresholds.values())
    for i, j in _runs(logits, base):
        if logits[i:j].mean() > thresholds[min(j - i, top)]:
            pred[i:j] = True
    return pred


class VocalizationReader:
    def __init__(self, thresholds_by_span_len, tap=9, lookahead=6, tail_max_frames=2, frame_head=None):
        self.thresholds = {int(k): float(v) for k, v in thresholds_by_span_len.items()}
        self.tap, self.lookahead, self.tail_max_frames = tap, lookahead, tail_max_frames
        self._head = frame_head            # (w_score, b_score, w_attn, b_attn) for frame_scores(); optional

    @classmethod
    def from_package(cls, path):
        """load vespervocalization_int8.pt (or an fp32 package of the same layout); packed int8 Linear weights are dequantized on load"""
        import torch
        b = torch.load(Path(path), map_location="cpu", weights_only=False)
        if b.get("quantized"):
            sd = b["quantized_state_dict"]
            w = {n: sd[f"{n}._packed_params._packed_params"] for n in ("score", "attn")}
            head = tuple(x for n in ("score", "attn") for x in (w[n][0].dequantize().float().reshape(-1), w[n][1].detach().float().reshape(-1)))
        else:
            head = tuple(x for k in ("frame_score", "attention") for x in (b[k]["weight"].float().reshape(-1), b[k]["bias"].float().reshape(-1)))
        return cls(b["thresholds_by_span_len"], b.get("tap", 9), b.get("lookahead", 6), b.get("tail_max_frames", 2), head)

    def frame_scores(self, tap_features):
        """(T, 1024) encoder tap -> (frame score, attention logit), each (T,). `pool_word_logits` turns these into word logits."""
        import torch
        ws, bs, wa, ba = self._head
        x = torch.as_tensor(tap_features).float()
        return (x @ ws + bs).numpy(), (x @ wa + ba).numpy()

    # ---- the three views --------------------------------------------------------------------------------------------------------------------
    def words(self, word_logits, words):
        base = min(self.thresholds.values())
        return [WordReading(w["text"], float(w["start"]), float(w["end"]), _sigmoid(float(l)), bool(l > base)) for l, w in zip(word_logits, words)]

    def segments(self, word_logits, words):
        """merge consecutive words with the same smoothed label into segments"""
        pred = whispered_words(word_logits, self.thresholds)
        out, i = [], 0
        while i < len(words):
            j = i
            while j < len(words) and pred[j] == pred[i]:
                j += 1
            out.append(Segment(float(words[i]["start"]), float(words[j - 1]["end"]), "whispered" if pred[i] else "normal",
                               _sigmoid(float(np.mean(word_logits[i:j]))), j - i, " ".join(w["text"] for w in words[i:j])))
            i = j
        return out

    def utterance(self, word_logits, words):
        pred = whispered_words(word_logits, self.thresholds)
        dur = np.array([max(float(w["end"]) - float(w["start"]), 1e-3) for w in words])
        share = float(dur[pred].sum() / dur.sum()) if len(dur) else 0.0
        score = _sigmoid(float((np.asarray(word_logits) * dur).sum() / dur.sum())) if len(dur) else 0.5
        return Utterance("whispered" if share > 0.5 else "normal", share, score, len(words))

    def read(self, word_logits, words, granularity="segment"):
        """granularity: "word" | "segment" (default) | "utterance". Returns a list of WordReading / Segment, or one Utterance."""
        if granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {GRANULARITIES}, got {granularity!r}")
        if len(word_logits) != len(words):
            raise ValueError(f"{len(word_logits)} word logits for {len(words)} words")
        return getattr(self, {"word": "words", "segment": "segments", "utterance": "utterance"}[granularity])(word_logits, words)


def pool_word_logits(frame_score, attn_logit, spans):
    """attention-pool frame scores over each word's speech frames (`spans`: list of frame-index lists, as the ASR's word emission gives them, plus
    the head's short trailing frames) -> one logit per word. This is the same pooling the head was trained with."""
    out = []
    for idx in spans:
        a = np.asarray(attn_logit)[idx]
        w = np.exp(a - a.max()); w /= w.sum()
        out.append(float((w * np.asarray(frame_score)[idx]).sum()))
    return np.array(out)


def to_dict(result):
    return [asdict(r) for r in result] if isinstance(result, list) else asdict(result)
