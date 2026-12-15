"""VesperASR runtime: audio in, words + turn decisions + whisper labels out, chunk by chunk.

  from vesperasr import VesperASR
  rt = VesperASR("models")                      # folder with the ONNX backbone and the head bundles (see README)
  s = rt.stream("balanced")                     # one conversation: push the user's audio
  s.tts_playing = False                         # True while your TTS plays
  for ev in s.push(user_pcm):                   # float32 mono 16 kHz, any block length
      print(ev)                                 # Word / Send / Commit / Cancel / Transcript / Interrupt events, in time order
  for ev in s.finish(): ...
  s.policy.set_preset("patient")                # how eager to be, change it any time
  rt.stream(policy="threshold")                  # or plain hold / complete from the end-of-turn probability (see README)

What your application supplies: the LLM, the TTS, and a microphone signal that does not contain the agent's voice (headphones, or the echo
cancellation of the browser, phone or call platform). VesperASR does no echo cancellation.

Only the user's audio is encoded: Silero VAD (32 ms), an 80-bin log-mel (20 ms) and the Nemotron streaming encoder (560 ms chunks, ONNX), whose taps
9/12/14/16 are int8-quantised and PCA-compressed. VesperTurn (one 20M-parameter int8 network) turns those into, every
20 ms: the chance the floor passes now (end of turn), that the user is interrupting, what kind of pause this is, whether they will speak again, and
whether an answer now is worth the risk. vesper_send_policy turns that into Send (hand the words to the LLM), Commit (start talking) and Cancel;
the VesperVocalization head labels each word whispered or normal from tap 9.
"""
import bisect
import collections
import contextlib
import math
import os
import threading
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from vesper_hist import Frames, Hist
from vesper_send_policy import EOT_THRESHOLD, SIGNALS, SendPolicy, ThresholdPolicy, end_of_turn_probability
from vesper_vocalization import pool_word_logits

HERE = Path(__file__).resolve().parent
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")     # raised while loading the head files; harmless
FR = 0.02                    # head frame: 20 ms
CHUNK_S = 0.56               # encoder chunk: 7 frames of 80 ms
RULE_D, RULE_GAP = 0.5, 0.3
DIALOGUE_ACTS = ("turn", "backchannel", "floor_take", "no_floor_take")
WIN = 1500                   # frames of context the heads were trained and scored with (30 s)
PROBE_STEPS = (2, 4, 6)      # the turn model reads probes of the filling chunk made this many 80 ms steps into it
PROBE_ONSET, PROBE_TRAIL = 50, 150      # frames: probes run in the first 1 s of speech and the first 3 s of quiet after it
MAX_PUSH = 16000             # longer pushes are fed in pieces, so every probe still finds the encoder state of its chunk
BLANK = 13087
# the encoder takes a language prompt (index into the model's prompt dictionary); 'auto' lets the model pick the language and switch between them. The heads were trained on en-US encoder features
PROMPTS = {"en-US": 0, "en": 0, "en-GB": 1, "es": 3, "es-ES": 2, "zh": 4, "hi": 6, "ar": 7, "fr": 8, "de": 9, "ja": 10, "ru": 11, "pt": 13, "pt-BR": 12, "ko": 14, "it": 15, "nl": 16, "pl": 17, "tr": 18, "uk": 19, "auto": 101}
__version__ = "1.0.3"
MODELS_VERSION = "1.0.2"       # the model files this code runs, as stored in their metadata (checked at load); also the release get_models.py downloads
PHASES = (0,)                 # staggered encoder phases in 80 ms steps: a second encoder pass on the audio delayed by 4 x 80 ms releases a chunk 320 ms apart from the first,
                             # so the heads always read a meaning feature at most 240 ms old (instead of up to 560 ms); (0,) = a single encoder pass


def _asset(name):
    p = HERE / "assets" / name
    if p.is_file():
        return p
    import vesperasr_data                       # a pip install carries the same files in this package
    return Path(vesperasr_data.__file__).resolve().parent / name


# ------------------------------------------------------------------------------------------------------------------------- front-end
class Mel128:
    """NeMo's log-mel (128 bins, 10 ms hop, center=True, preemphasis 0.97), computed frame by frame as the audio arrives.
    Frame f needs samples up to 160 f + 255, so only the very last frames of a stream use the reflected right edge (see `flush`)."""

    def __init__(self):
        self.fb = np.load(_asset("nemo_mel_fb.npy"))                    # (128, 257)
        w = np.zeros(512, np.float32); w[56:456] = np.load(_asset("nemo_window.npy")); self.win = w
        self.y = np.zeros(0, np.float32)           # preemphasised audio, with the 256-sample reflected left edge once it exists
        self.raw_tail = np.float32(0.0); self.n = 0; self.f0 = 0; self.base = 0   # samples seen, next frame, frame index of y[0]
        self.started = False; self.head = []

    def _frames(self, f_to):
        out = []
        while self.f0 < f_to and (self.f0 - self.base) * 160 + 512 <= len(self.y):
            a = (self.f0 - self.base) * 160
            p = np.abs(np.fft.rfft(self.y[a:a + 512] * self.win)) ** 2
            out.append(np.log(self.fb @ p.astype(np.float32) + 2.0 ** -24)); self.f0 += 1
        if self.f0 - self.base > 4000:                 # drop consumed audio
            k = (self.f0 - self.base - 10) * 160; self.y = self.y[k:]; self.base += k // 160
        return np.array(out, np.float32).reshape(-1, 128)

    def push(self, x):
        x = np.asarray(x, np.float32)
        pre = np.concatenate([[x[0] - 0.97 * self.raw_tail], x[1:] - 0.97 * x[:-1]]).astype(np.float32) if len(x) else x
        if len(x):
            self.raw_tail = x[-1]
        self.n += len(x)
        if not self.started:
            self.head.append(pre)
            if self.n <= 256:
                return np.zeros((0, 128), np.float32)
            allp = np.concatenate(self.head); self.head = []; self.started = True
            self.y = np.concatenate([allp[256:0:-1], allp])
        else:
            self.y = np.concatenate([self.y, pre])
        return self._frames(10 ** 9)

    def flush(self):
        """end of stream: reflect the right edge, emit the remaining frames (NeMo computes n//160 + 1 frames and zeroes the last one)"""
        if not self.started:
            return np.zeros((0, 128), np.float32)
        tail = self.y[-257:-1][::-1]
        self.y = np.concatenate([self.y, tail])
        out = self._frames(self.n // 160 + 1)
        if len(out) and self.f0 == self.n // 160 + 1:
            out[-1] = 0.0
        return out


class Vad:
    """Silero v5, 16 kHz, 512-sample frames, stateful. Returns a uint8 probability (p * 255) per 32 ms frame."""

    def __init__(self, sess):
        self.s = sess; self.state = np.zeros((2, 1, 128), np.float32); self.ctx = np.zeros(64, np.float32); self.buf = np.zeros(0, np.float32)

    def push(self, x):
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)]); out = []
        while len(self.buf) >= 512:
            c = self.buf[:512]; self.buf = self.buf[512:]
            p, self.state = self.s.run(None, {"input": np.concatenate([self.ctx, c])[None], "state": self.state, "sr": np.array(16000, np.int64)})[:2]
            self.ctx = c[-64:]; out.append(int(round(float(p.reshape(-1)[0]) * 255)))
        return out


class Mel80:
    """80-bin log-mel every 20 ms from a 32 ms window that ends at the frame (never sees the future), stored as uint8"""

    def __init__(self):
        self.fb = np.load(_asset("mel80_fb.npy")); self.win = np.hanning(513)[:-1].astype(np.float32)
        self.x = np.zeros(192, np.float32); self.t = 0

    def push(self, x):
        self.x = np.concatenate([self.x, np.asarray(x, np.float32)]); out = []
        while 320 * self.t + 512 <= len(self.x):
            p = np.abs(np.fft.rfft(self.x[320 * self.t:320 * self.t + 512] * self.win)) ** 2
            out.append(np.clip(np.round((np.log(p.astype(np.float32) @ self.fb + 1e-8) + 16.0) * 10.0), 0, 255).astype(np.uint8)); self.t += 1
        k = 320 * self.t
        if k > 64000:
            self.x = self.x[k:]; self.t = 0
        return out


# ---------------------------------------------------------------------------------------------------------------------- encoder + ASR
class Probe:
    """what a probe of the still-filling chunk saw (see `Backbone.probe`)"""
    __slots__ = ("j", "frame0", "n", "covers", "t_s", "codes", "tap9", "tokens", "pending")

    def __init__(self, chunk, frame0, n, covers, t_s):
        self.j, self.frame0, self.n = chunk, frame0, n      # chunk index, first encoder frame of the probed tail, frames in it
        self.covers, self.t_s = covers, t_s                 # audio seconds the probe saw, stream time it was made
        self.codes = self.tap9 = None                       # int8 codes for the turn model, raw tap 9 for the whisper head
        self.tokens = []                                    # [(piece_id, frame, t_s)], filled when the words are decoded
        self.pending = None                                 # decoder inputs still to be decoded


class Backbone:
    """Nemotron cache-aware streaming encoder (ONNX) + greedy RNN-T decode, one instance per audio channel.
    Chunking follows NeMo's streaming buffer: chunk 0 = 49 mel frames, then 9 frames of left context + 56 new ones, a last chunk only if it has >= 8 new frames (>= 12 when it is also the first)."""

    def __init__(self, sessions, prompt, decode=True, keep_tap9=True):
        self.enc, self.dec, self.joi = sessions; self.do_decode = decode; self.keep_tap9 = keep_tap9
        self.prompt = np.array([prompt], np.int64)                                     # the encoder's language prompt (PROMPTS)
        t = np.load(_asset("nem_taps.npz")); self.taps = [int(v) for v in t["taps"]]
        self.mean, self.W, self.pscale, self.tscale = t["mean"], t["W"], t["pca_scale"].reshape(-1), t["tap_scale"]
        self.cc = np.zeros((1, 24, 56, 1024), np.float32); self.ct = np.zeros((1, 24, 1024, 8), np.float32); self.cl = np.zeros(1, np.int64)
        self.mel = np.zeros((0, 128), np.float32); self.used = 0; self.j = 0           # buffered mel frames, consumed frames (global), chunk index
        self.base = 0                                                                  # global index of mel[0]
        self.snaps = {}; self.rel_all = Hist(); self._probes = {}; self._probe_warned = False                              # state before each recent chunk, chunk release times, cached probes
        self.codes, self.tap9, self.release = Hist(), [], Hist()                       # int8 (7, 256) per chunk, raw tap 9, chunk release time (old chunks are dropped by `trim`, indices stay absolute)
        self.fo = 0                                                                    # absolute index of the first tap frame still held in `codes`
        self.enc_frames = 0; self.tokens = Hist()                                          # [(piece_id, global 80 ms frame, chunk release s)]
        self.h = np.zeros((2, 1, 640), np.float32); self.c = np.zeros((2, 1, 640), np.float32); self._g = self._dec(BLANK)
        self.gate = None; self._quiet = None; self._held = None; self.skipped = 0; self.skip_flags = Hist(); self._skip_run = 0                          # gate(t0, t1) -> False puts a chunk on standby: no encoder or decoder pass

    def _dec(self, tok):
        o = self.dec.run(None, {"targets": np.array([[tok]], np.int32), "target_length": np.array([1], np.int32), "states.1": self.h, "onnx::Slice_3": self.c})
        self._next = (o[2], o[3]) if len(o) > 3 else (o[2], self.c); return o[0]

    def _decode(self, enc, chunk_release):
        for i in range(enc.shape[2]):
            for _ in range(5):
                lg = self.joi.run(None, {"encoder_outputs": enc[:, :, i:i + 1], "decoder_outputs": self._g})[0].reshape(-1)
                k = int(lg.argmax())
                if k == BLANK:
                    break
                self.tokens.append((k, self.enc_frames + i, chunk_release)); self.h, self.c = self._next
                self._g = self._dec(k); self.h, self.c = self._next
        self.enc_frames += enc.shape[2]

    def _skip(self, release):
        """standby: a chunk of silence is not encoded; the heads get the codes of the last silent chunk that was"""
        codes, tap = self._quiet
        self.codes.append(codes)
        if self.keep_tap9:
            self.tap9.append(tap)
        self.release.append(release); self.enc_frames += codes.shape[0]; self.skipped += 1; self._skip_run += 1

    def _rewarm(self, start):
        """waking from standby: run the encoder over the last few skipped (silent) chunks, state only, so the cache holds the audio just before the speech"""
        for k in range(min(WARM_CHUNKS, self._skip_run), 0, -1):                       # only chunks that were really skipped: none is applied twice
            a = start - 56 * k - 9 - self.base
            if a < 0 or start - 56 * k < 0:
                continue
            x = np.ascontiguousarray(self.mel[a:a + 65].T[None], np.float32)
            o = self.enc.run(None, {"audio_signal": x, "length": np.array([x.shape[2]], np.int64), "cache_last_channel": self.cc, "cache_last_time": self.ct,
                                    "cache_last_channel_len": self.cl, "prompt_index": self.prompt})
            self.cc, self.ct, self.cl = o[2], o[3], o[4]

    def _run(self, frames, release, quiet=False):
        self._skip_run = 0
        x = np.ascontiguousarray(frames.T[None], np.float32)
        o = self.enc.run(None, {"audio_signal": x, "length": np.array([x.shape[2]], np.int64), "cache_last_channel": self.cc, "cache_last_time": self.ct,
                                "cache_last_channel_len": self.cl, "prompt_index": self.prompt})
        enc, n = o[0], int(o[1][0]); self.cc, self.ct, self.cl = o[2], o[3], o[4]
        if n <= 0:
            return
        taps = [o[5 + k][0, :n] for k in range(4)]
        self.codes.append(self._code(taps))
        if self.keep_tap9:
            self.tap9.append(taps[0])
        if quiet and n == 7:
            self._quiet = (self.codes[-1], taps[0])
        self.release.append(release)
        if self.do_decode:
            self._decode(enc[:, :, :n], release)
        else:
            self.enc_frames += n

    def _code(self, taps):
        """the four encoder taps as the (frames, 256) int8 codes the turn model reads"""
        z = []
        for k in range(4):
            q = np.clip(np.round(taps[k] / self.tscale[k]), -127, 127) * self.tscale[k]       # per-channel int8 tap
            z.append((q - self.mean[k]) @ self.W[k])
        return np.clip(np.round(np.concatenate(z, 1) / self.pscale), -127, 127).astype(np.int8)

    def tail_codes(self, j, k):
        """codes of the last four encoder frames of the probe k x 80 ms into filling chunk j (earlier places repeat the oldest);
        None when there is no probe to trust: no state for that chunk, or the chunk before it was skipped on standby"""
        if j - 1 >= len(self.skip_flags) or (j - 1 >= self.skip_flags.o and self.skip_flags[j - 1]):
            return None
        r = self.probe(j * CHUNK_S - 0.07 + 0.08 * k, words=False)
        if r is None or r.j != j or r.codes is None:
            return None
        c = r.codes[-4:]
        return np.concatenate([np.repeat(c[:1], 4 - len(c), 0), c])

    def trim(self, keep_frame, keep_chunks=64):
        """forget what nothing will read again: tap frames before `keep_frame` (whole chunks only), consumed tokens (the caller trims those), and the old release times"""
        a = self.codes.a
        while len(a) > 1 and self.fo + len(a[0]) <= keep_frame:
            self.fo += len(a[0]); del a[0]; self.codes.o += 1
        for h in (self.release, self.rel_all, self.skip_flags):
            h.trim(len(h) - keep_chunks)

    def _state(self):
        return (self.cc, self.ct, self.cl, self.h, self.c, self._g, self._next, self.enc_frames, self.used)

    def _dec_s(self, tok, h, c):
        o = self.dec.run(None, {"targets": np.array([[tok]], np.int32), "target_length": np.array([1], np.int32), "states.1": h, "onnx::Slice_3": c})
        return o[0], ((o[2], o[3]) if len(o) > 3 else (o[2], c))

    def probe(self, t_s, words=True):
        """A provisional look at the chunk that is still filling, as of stream time t_s. The committed state is not touched: the audio that
        has arrived (in 80 ms steps) is encoded from the cache as it stood when t_s began. This lets a send be judged complete about 0.2 s
        after the last word instead of when the 560 ms chunk closes. words=False skips the transcript decode (the turn model reads only the
        codes). Returns a `Probe`, or None when there is nothing new to look at"""
        chunk = self.rel_all.o + bisect.bisect_right(self.rel_all.a, t_s + 1e-9)
        state = self._state() if chunk >= self.j else self.snaps.get(chunk)
        if state is None:
            return None
        cache_channel, cache_time, cache_len, h, c, dec_out, dec_next, frame0, used = state
        need = 49 if chunk == 0 else 56
        arrived = int((t_s * 16000 - 256) // 160) + 1                                  # complete mel frames at t_s
        fresh = min(min(arrived, self.base + len(self.mel)) - used, need - 1)          # mel frames past the committed ones
        if fresh < 4:
            return None
        padded = min(-(-fresh // 8) * 8, (need - 1) // 8 * 8)                          # the encoder strides 8 frames; a partial block repeats the last frame
        fresh = min(fresh, padded)
        key = (chunk, fresh)
        probe = self._probes.get(key)
        if probe is None:
            first = used - (0 if chunk == 0 else 9) - self.base
            mel = self.mel[first:used + fresh - self.base]
            if fresh < padded:
                mel = np.concatenate([mel, np.repeat(mel[-1:], padded - fresh, 0)])
            audio = np.ascontiguousarray(mel.T[None], np.float32)
            feeds = {"audio_signal": audio, "length": np.array([audio.shape[2]], np.int64), "cache_last_channel": cache_channel,
                     "cache_last_time": cache_time, "cache_last_channel_len": cache_len, "prompt_index": self.prompt}
            try:
                out = self.enc.probe(feeds) if hasattr(self.enc, "probe") else self.enc.run(None, feeds)     # the CUDA graph takes probes too
            except Exception as error:                                                 # a probe is optional: the closed chunk still carries the words
                if not self._probe_warned:
                    self._probe_warned = True
                    warnings.warn(f"an encoder probe failed ({type(error).__name__}: {error}); the stream continues without it", RuntimeWarning, stacklevel=2)
                return None
            n = max(int(out[1][0]), 0)
            probe = Probe(chunk, frame0, n, (used + fresh) * 0.01, t_s)
            if n:
                probe.codes = self._code([out[5 + i][0, :n] for i in range(4)])
                probe.tap9 = out[5][0, :n]
                probe.pending = (out[0][:, :, :n], h, c, dec_out, dec_next)
            if len(self._probes) > 64:
                self._probes.clear()
            self._probes[key] = probe
        if words and probe.pending is not None:
            self._decode_probe(probe)
        return probe

    def _decode_probe(self, probe):
        """greedy RNN-T decode of a probe's frames, on a copy of the decoder state"""
        enc, h, c, dec_out, dec_next = probe.pending
        for i in range(enc.shape[2]):
            for _ in range(5):
                token = int(self.joi.run(None, {"encoder_outputs": enc[:, :, i:i + 1], "decoder_outputs": dec_out})[0].reshape(-1).argmax())
                if token == BLANK:
                    break
                probe.tokens.append((token, probe.frame0 + i, probe.t_s)); h, c = dec_next
                dec_out, dec_next = self._dec_s(token, h, c); h, c = dec_next
        probe.pending = None

    def push(self, mel_frames, final=False, dur_s=None):
        self.mel = np.concatenate([self.mel, mel_frames])
        while True:
            need = 49 if self.j == 0 else 56
            avail = self.base + len(self.mel) - self.used
            if avail >= need or (final and avail >= (8 if self.j > 0 else 12)):       # a final stub too short for the encoder (under 80 ms, or 120 ms with no earlier chunk) holds no word
                take = min(need, avail)
                lo = self.used - (0 if self.j == 0 else 9) - self.base
                rel = (self.used + take) * 0.01 if dur_s is None else min((self.used + take) * 0.01, dur_s)
                self.snaps[self.j] = self._state(); self.snaps.pop(self.j - 6, None); self.rel_all.append(rel)
                act = True if self.gate is None or final or self.j == 0 else self.gate(self.used * 0.01, (self.used + take) * 0.01)
                chunk = self.mel[lo:self.used + take - self.base]
                if act is False and self._quiet is not None and take == 56:
                    if self._held is not None:                               # the held chunk stayed silent: it never needs the encoder
                        self._skip(self._held[1]); self.skip_flags.append(True)
                    self._held = (chunk.copy(), rel, self.used)               # pre-roll: hold this one back until the next chunk shows whether speech began in it
                else:
                    if self._held is not None:                               # speech began: encode the held chunk first, so the first phoneme is not lost
                        self._rewarm(self._held[2])
                        self._run(self._held[0], self._held[1], quiet=True); self.skip_flags.append(False); self._held = None
                    self._run(chunk, rel, quiet=(act is None)); self.skip_flags.append(False)
                self.used += take; self.j += 1
                if self.used - self.base > 4000:
                    k = self.used - 9 - 400 - self.base
                    if k > 0:
                        self.mel = self.mel[k:]; self.base += k
            else:
                break


def _mark_kind(core):
    """where a piece without letters or digits goes in the written form of the words: "mark" (a combining vowel / tone mark, part of the open
    word), "open" (¿ ¡ ( “: starts the next word), "close" (. , ? ! 。 ، ।: ends the open word) or "either" (' " - and symbols: inside or after the
    open word, else before the next one). By Unicode category, so it is the same for every language and for speech that switches between them"""
    cat = unicodedata.category(core[0])
    if cat[0] == "M":
        return "mark"
    if cat in ("Ps", "Pi") or core[0] in "¿¡":
        return "open"
    if cat[0] == "P" and core[0] not in "'\"" and cat != "Pd":
        return "close"
    return "either"


class WordStream:
    """RNN-T pieces -> words. A word appears (is 'released') in the chunk that carries its first piece; it is closed, and emitted, when the next word
    starts or the stream ends. <lang> tags are skipped. The text of a word is what it is spelled with: letters, digits, the vowel and tone marks
    that belong to it, and an apostrophe inside it ("we're"); its written form also keeps the punctuation the model put around it ("yourself?").
    Neither decides anything: the word's timing does. A mark that arrives after its word was closed is dropped, and a word is never revised."""

    def __init__(self, vocab):
        self.v = vocab; self.cur = None; self.fresh = True; self.pre = ""; self.loose = False   # pre: marks waiting for the next word
        self.apos = False                                                                  # an apostrophe ends the open word so far: text keeps it if the word goes on

    def feed(self, tokens):
        """-> (release times of words that started, closed words [(text, first_frame, last_frame, release_s, written)])"""
        starts, closed = [], []
        for tid, fr, rel in tokens:
            piece = self.v[tid]
            if piece.startswith("<") and piece.endswith(">"):
                continue
            core = piece.lstrip("▁")
            if piece.startswith("▁"):
                if self.pre and self.loose and self.cur is not None:   # a dash or quote between spaces stands alone: "now - then"
                    self.cur[4] += " " + self.pre; self.pre = ""
                self.fresh = True
            if not core:
                continue
            if not any(ch.isalnum() for ch in core):
                self._mark(core)
                continue
            if self.fresh or self.cur is None:
                if self.cur is not None:
                    closed.append(tuple(self.cur))
                self.cur = [core, fr, fr, rel, self.pre + core]; starts.append(rel); self.fresh = False; self.pre = ""
            else:
                self.cur[0] += ("'" if self.apos else "") + core; self.cur[2] = fr; self.cur[4] += core
            self.apos = False
        return starts, closed

    def _mark(self, core):
        kind = _mark_kind(core)
        if kind == "open" or (kind == "either" and (self.fresh or self.cur is None)):
            self.pre += core; self.loose = kind == "either"
        elif self.cur is not None and not self.cur[4].endswith(core):       # "close", "mark", or "either" inside the word; no doubled mark
            self.cur[4] += core
            if kind == "mark":                                               # a vowel or tone sign is part of the word's spelling
                self.cur[0] += core
            self.apos = core == "'" and not self.fresh

    def close(self):
        """close the open word (end of stream or a send); the next piece starts a new word. A mark waiting for a next word is dropped"""
        out = [tuple(self.cur)] if self.cur is not None else []
        self.cur = None; self.fresh = True; self.pre = ""; self.apos = False
        return out


# ---------------------------------------------------------------------------------------------------------------------------- the heads
class Struct:
    """causal VAD-geometry features per channel (speech, run, gap, overlap-at-onset, duration-rule flag), one 20 ms frame at a time"""

    def __init__(self):
        self.t = 0; self.run = [0, 0]; self.last_on = [-10 ** 9, -10 ** 9]; self.ov = [False, False]; self.hist = [[], []]; self.off = 0

    def step(self, v0, v1):
        s = (v0 > 127, v1 > 127); self.hist[0].append(s[0]); self.hist[1].append(s[1]); out = []
        g, cap, t = int(RULE_GAP / FR), 150, self.t
        for c in (0, 1):
            if s[c]:
                self.run[c] += 1; self.last_on[c] = t
                if self.run[c] == 1:
                    onset = t; lo = max(onset - g, 0); self.ov[c] = any(self.hist[1 - c][lo - self.off:onset - self.off])
            else:
                self.run[c] = 0
            gap = 0 if s[c] else min(t - self.last_on[c], cap)
            ov = self.ov[c] if s[c] else False; run = self.run[c]
            out.append([float(s[c]), min(run, cap) / cap, gap / cap, float(ov), float(ov and run >= int(RULE_D / FR))])
        self.t += 1
        if len(self.hist[0]) > 400:
            self.off += len(self.hist[0]) - 200; self.hist = [h[-200:] for h in self.hist]
        return np.array(out[0] + out[1], np.float16)


def nem_features(codes, t, phases=(0,)):
    """(1026,) Nemotron feature for 20 ms frame t from the int8 codes of the complete chunks: [latest frame, chunk mean, age] for both channels.
    codes: per phase, a list over channels of an (frames, 256) int8 array (a single phase may be given as the plain channel list); chunk 0 gives 5
    frames, every later chunk 7. Phase p runs the encoder on audio delayed by p x 80 ms; the frame reads the freshest complete chunk over the phases.
    After nch complete chunks the last frame is 7*nch-3; the chunk mean is over the 7 frames ending there (window clipped at 0, as in training)."""
    if isinstance(codes[0], np.ndarray):
        codes = [codes]
    te = (t + 1) * FR; best = None
    for i, p in enumerate(phases):
        nch = int(math.floor((te + p * 0.08) / CHUNK_S + 1e-9)); age = te + p * 0.08 - nch * CHUNK_S
        if nch >= 1 and (best is None or age < best[0]):
            best = (age, nch, i)
    if best is None:
        return np.zeros(1026, np.float32)
    age, nch, i = best; f = 7 * nch - 3
    if f >= len(codes[i][0]):
        return np.zeros(1026, np.float32)
    w = np.clip(np.arange(f - 6, f + 1), 0, None)
    c = codes[i][0]                                                                      # the user's channel; the heads were trained with the agent's half zeroed
    u = np.concatenate([c[f].astype(np.float32) / 32.0, c[w].astype(np.float32).mean(0) / 32.0, [age / CHUNK_S]])
    return np.concatenate([u, np.zeros_like(u)]).astype(np.float32)


def dialogue_act(aux_row, speaker, at="end"):
    """one frame of the turn head's dialogue-act output (the per-group softmax, 16 values) as {act: probability};
    at = "end" (what this speaker's speech ending is) or "onset" (what their speech starting is). Informational: nothing in the send path reads it"""
    g = (0 if at == "end" else 2) + speaker
    return dict(zip(DIALOGUE_ACTS, (float(x) for x in aux_row[4 * g:4 * g + 4])))


class Turn:
    """VesperTurn over the recognizer's frames, its newest tail probe, the mel and the voice activity"""

    def __init__(self, bundle, dev="cpu"):
        import torch
        from vesper_turn import GraphTurnNetwork, TurnNetwork
        b = torch.load(bundle, map_location="cpu", weights_only=True); self.dev = dev; self.meta = b.get("meta", {})
        self.net = (GraphTurnNetwork if dev.startswith("cuda") and not os.environ.get("VESPER_NO_GRAPH") else TurnNetwork)(b, dev, WIN)
        self.int_source = "head"                                   # the policy file sets it: "floor" (the user's share of the floor forecast), "head" or "mix"
        self.threads = 1                                           # intra-op threads for the batched matmuls on the CPU (set by VesperASR)

    def new_state(self):
        """a fresh per-conversation state; every stream owns one, so streams share the loaded model without sharing anything else"""
        return self.net.new_state()

    def step(self, mel_u8, vad_u8, stf, nem, state, frames=None, probes=None):
        """mel_u8 (2,n,80) uint8, vad_u8 (n,2) uint8, stf (n,10), nem (n,1026); frames (int8 groups (U,7,256), index (n,)) and
        probes (int8 groups (V,4,256), step (V,), index (n,)) as `TailProbes.inputs` returns them
        -> hazards (n,4) [EOT user, 0, barge-in user, take-over user], acts (n,16), sig (n, len(SIGNALS)) for the send policy, why (n,4)"""
        import torch
        tensor = lambda x: torch.from_numpy(x).to(self.dev)
        if frames is not None:
            frames = (tensor(frames[0]).float() / 32.0, tensor(frames[1]))
        if probes is not None:
            probes = (tensor(probes[0]).float() / 32.0, tensor(probes[1]), tensor(probes[2]))
        torch.set_num_threads(self.threads)
        try:
            out = self.net.step(tensor(mel_u8.astype(np.float32)), tensor(vad_u8.astype(np.float32) / 255.0), tensor(stf.astype(np.float32)),
                                tensor(nem.astype(np.float32)), state, frames, probes)
        finally:
            torch.set_num_threads(1)
        n = nem.shape[0]
        hazards = np.zeros((n, 4), np.float32)
        future = out["future"]
        hazards[:, 0] = end_of_turn_probability(out["event"][:, 0].cpu().numpy(), future[:, 2].cpu().numpy(), future[:, 3].cpu().numpy())
        if self.int_source == "floor":
            interrupt = out["floor"][:, 0, 2:].mean(-1)
        else:
            interrupt = out["mix" if self.int_source == "mix" else "event"][:, 1]
        hazards[:, 2] = interrupt.cpu().numpy()
        hazards[:, 3] = out["floor"][:, 0, 2:].mean(-1).cpu().numpy()   # take-over: the floor the user is expected to hold 0.7-2.4 s ahead (reported, barge-in does not read it)
        acts = np.zeros((n, 16), np.float32)
        acts[:, 0:4] = acts[:, 8:12] = out["acts"].cpu().numpy()      # the user's ending / onset; nothing is read for the agent
        return hazards, acts, self.signals(out).float().cpu(), out["why"].float().cpu().numpy()

    @staticmethod
    def signals(out):
        """the model's outputs as (n, len(SIGNALS)) numbers in 0..1, in the order of vesper_send_policy.SIGNALS"""
        import torch
        column = lambda x, i: x[:, i:i + 1]
        total = lambda x: x.sum(-1, keepdim=True)
        mean = lambda x: x.mean(-1, keepdim=True)
        resume, following, stretch = out["resume"], out["next"], out["stretch"]
        next_words, future, floor = out["next_words"], out["future"], out["floor"]
        columns = dict(
            br_eot=column(out["event"], 0), eot_why=out["done"], x_finished=out["finished"], x_done=out["over"],
            risk_new=column(resume, 4), risk_new1=column(resume, 2), risk=column(resume, 4),
            go_patient=column(out["go"], 0), go_quick=column(out["go"], 1), when=out["when"], now=out["now"],
            mix_eot=column(out["mix"], 0), mix_int=column(out["mix"], 1),
            left_none=column(out["words_left"], 0), left_two=total(out["words_left"][:, :3]),
            next_user=total(following[:, :4]), next_user_floor=column(following, 0) + column(following, 2), next_other=total(following[:, 4:8]),
            cur_backchannel=column(stretch, 1), cur_floor=column(stretch, 0) + column(stretch, 2), noise=column(out["sound"], 1),
            word_02=column(next_words[:, 0], 0), word_04=total(next_words[:, 0, :2]), word_10=total(next_words[:, 0, :4]),
            word_30=total(next_words[:, 0, :7]), word2_10=total(next_words[:, 1, :4]),
            user_02=column(future, 0), user_06=column(future, 1), user_12=column(future, 2), user_20=column(future, 3),
            other_06=column(future, 5), other_20=column(future, 7),
            floor_user=mean(floor[:, 0, :3]), floor_user_late=mean(floor[:, 0, 3:]), floor_other=mean(floor[:, 1, :3]),
            complete=out["complete"], cut_off=out["cut_off"])
        return torch.cat([columns[name] for name in SIGNALS], -1).clamp(0, 1)


class TailProbes:
    """which recognizer inputs each 20 ms frame reads, timed as in training.

    Chunk frames: the seven of the last closed chunk. Probes: looks at the chunk still filling, made 160, 320 and 480 ms into it, and only
    near a decision (the user's first PROBE_ONSET frames of speech, or the first PROBE_TRAIL frames of quiet after it): each costs an
    encoder pass"""

    def __init__(self, onset=PROBE_ONSET, trail=PROBE_TRAIL):
        self.onset, self.trail = onset, trail
        self.last_quiet, self.last_voiced = -1, -10 ** 9
        self.made = 0                              # probes encoded so far
        self._recent = {}                          # (chunk, step) -> codes: a probe serves several calls

    def near(self, t, voiced):
        if voiced:
            self.last_voiced = t
            return t - self.last_quiet <= self.onset
        self.last_quiet = t
        return t - self.last_voiced <= self.trail

    def inputs(self, ts, voiced, codes, backbone):
        """ts: frame numbers; voiced: bool per frame; codes: the closed chunks' int8 frames; backbone: the user's `Backbone`
        -> (chunk frames or None, probes or None), in the layout `vesper_turn` documents"""
        n = len(ts)
        frame_slot, probe_slot = {}, {}
        frame_groups, probe_groups, probe_steps = [], [], []
        frame_index, probe_index = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
        for i, t in enumerate(ts):
            end_s = (t + 1) * FR
            chunk = int(math.floor(end_s / CHUNK_S + 1e-9))
            last = 7 * chunk - 3                                                     # the frame of the closed chunks this 20 ms frame reads up to
            if chunk >= 1 and last < len(codes):
                if last not in frame_slot:
                    frame_slot[last] = len(frame_groups)
                    frame_groups.append(codes[np.clip(np.arange(last - 6, last + 1), 0, None)])
                frame_index[i] = frame_slot[last]
            near = self.near(t, bool(voiced[i]))
            steps_in = int(math.floor((end_s - chunk * CHUNK_S) / 0.08 + 1e-6))      # 80 ms steps into the filling chunk
            step = min(steps_in // 2, len(PROBE_STEPS)) - 1
            if not near or chunk < 1 or step < 0:
                continue
            key = (chunk, step)
            if key not in probe_slot:
                got = self._recent.get(key)
                if got is None:
                    got = backbone.tail_codes(chunk, PROBE_STEPS[step])
                    if got is None:
                        continue
                    self.made += 1
                    self._recent[key] = got
                    if len(self._recent) > 16:
                        del self._recent[next(iter(self._recent))]
                probe_slot[key] = len(probe_groups)
                probe_groups.append(got)
                probe_steps.append(step)
            probe_index[i] = probe_slot[key]
        frames = (np.stack(frame_groups), frame_index) if frame_groups else None
        probes = (np.stack(probe_groups), np.array(probe_steps, np.int64), probe_index) if probe_groups else None
        return frames, probes


# ----------------------------------------------------------------------------------------------------------------------------- pipeline
@dataclass
class Word:
    text: str
    start: float          # s, from the first / last encoder frame (80 ms) that emitted a piece of the word
    end: float
    release: float        # s, the end of the 560 ms chunk that carried the word's first piece
    whisper: float = 0.0  # VesperVocalization word score, 0 normal to 1 whispered (0.5 is on the fence)
    punctuated: str = ""  # the word as the model wrote it, with its punctuation ("we're", "yourself?"); defaults to text. Informational: nothing reads it

    def __post_init__(self):
        self.punctuated = self.punctuated or self.text


@dataclass
class Send:
    t: float              # hand the transcript to the LLM now (the ASR has released every word). Keep the reply silent until the Commit
    risk: float = 0.0     # the reply policy's risk that the user goes on, at that frame
    reason: str = ""      # "send", "cap" (3 s of silence), or "end of stream"
    act: dict = None      # what that ending is according to the dialogue-act reading: {turn, backchannel, floor_take, no_floor_take} probabilities
    why: dict = None      # what kind of pause the model reads this as: {finished, added_more, mid_thought, trailed_off} probabilities


@dataclass
class Transcript:
    t: float              # the send this transcript belongs to
    ready: float          # stream time the transcript was complete (= the send: sends wait for the ASR)
    text: str
    whisper: object       # vesper_vocalization.Utterance for the turn (label, whispered share, score)
    segments: list        # vesper_vocalization.Segment list
    words: list
    punctuated: str = ""  # the same words as the model wrote them, with punctuation (Word.punctuated); defaults to text

    def __post_init__(self):
        self.punctuated = self.punctuated or self.text


@dataclass
class Interrupt:
    t: float              # the user is barging in on the agent while it speaks (the INT hazard fired): stop the TTS now
    act: dict = None      # dialogue-act reading of the user's speech start so far: {turn, backchannel, floor_take, no_floor_take}


@dataclass
class Duck:
    t: float              # optional (stream(duck=True)): the user just made a sound while the agent speaks: lower your TTS volume now. An Interrupt may follow (stop the TTS) or an Unduck (bring it back)


@dataclass
class Unduck:
    t: float              # the user went quiet without interrupting (or the agent stopped speaking): restore your TTS volume


@dataclass
class Transcription:
    text: str              # every word of the recording, in order
    words: list            # the `Word`s (start, end, whisper score)
    events: list           # all events in stream-time order (Word, Send, Transcript, Cancel, ...): the send policy replayed over the file
    punctuated: str = ""   # every word as the model wrote it, with punctuation; defaults to text

    def __post_init__(self):
        self.punctuated = self.punctuated or self.text


@dataclass
class Commit:
    t: float              # start talking: let the reply started at the Send become audible. May come on the same frame as the Send
    why: dict = None      # the pause as read at this frame (see Send.why)


@dataclass
class Cancel:
    t: float              # the user went on after a send: drop the work started from it
    committed: bool = True  # whether the cancelled send had been committed; False means no output left the agent, so the work can be dropped silently


class VesperASR:
    """loads everything once; `stream()` opens one conversation. `models` holds the ONNX backbone, decoder, joiner and the head bundles."""

    def __init__(self, models, device="auto", phases=PHASES, threads=None, lang="en-US", warmup=True, vocalization=True, memory_pool=True):
        """device: "auto" (the GPU if torch sees one, else the CPU; an encoder that cannot use the GPU runs on the CPU with a warning saying why), "cpu", or
        "cuda" (turn head and encoder on the GPU; raises if the encoder cannot). Both give the same results to float rounding.
        lang: the ASR language prompt: "en-US" (default; what the heads were trained on), another key of PROMPTS, or "auto" to let the model pick and switch.
        threads: CPU threads for the encoder (default: a third of the logical cores, at most 6). On the CPU the turn model uses up to 2 of them.
        vocalization: False leaves the whisper head out: its file is not needed, `Word.whisper` stays 0, `Transcript.whisper` is None and `Transcript.segments` is empty. Nothing else changes.
        memory_pool: when the encoder runs on the CPU, let ONNX Runtime keep its working memory between passes: about 10% faster. It costs under 0.1 GB of RAM with the CPU encoder file, about 0.9 GB without it.
        warmup: run a short synthetic stream at load (about a second) so the first real chunk does not pay the one-time CUDA / ONNX initialisation."""
        import os
        import torch                                       # before onnxruntime: it puts torch's CUDA / cuDNN DLLs on the search path the CUDA provider uses
        import onnxruntime as ort
        from vesper_vocalization import VocalizationReader
        from vesper_send_policy import SendScorer
        from vesper_graph_encoder import CUDA_OPTIONS
        self.models = Path(models)
        if not (lang in PROMPTS or (str(lang).isdecimal() and int(lang) <= PROMPTS["auto"])):
            raise ValueError(f"lang must be one of {', '.join(PROMPTS)} or a prompt index from 0 to {PROMPTS['auto']}, got {lang!r}")
        if threads is not None and not (isinstance(threads, int) and threads >= 0):
            raise ValueError(f"threads must be a whole number, 0 or more (0 or None: the default), got {threads!r}")
        if not isinstance(device, str):
            raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {device!r}")
        self.prompt = PROMPTS[lang] if lang in PROMPTS else int(lang)
        torch.set_num_threads(1)           # the per-block ops are small; one thread is fastest
        self.dev = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        if self.dev not in ("cpu",) and not self.dev.startswith("cuda"):
            raise ValueError(f"device must be 'auto', 'cpu' or 'cuda', got {device!r}")
        if self.dev.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' needs a CUDA build of torch (pip install torch --index-url https://download.pytorch.org/whl/cu128)")
        o = ort.SessionOptions(); o.intra_op_num_threads = threads or max(1, min(6, (os.cpu_count() or 4) // 3)); o.enable_cpu_mem_arena = bool(memory_pool) and not self.dev.startswith("cuda"); o.enable_mem_pattern = False; o.log_severity_level = 3
        def find(f):                                                       # files may sit in subfolders (the release bundle layout)
            for p in self.models.rglob(f):
                return p
            raise FileNotFoundError(f"{f} not found under {self.models}: download the release files into it with: python get_models.py {self.models}")
        self.find = find
        shipped = next(iter(self.models.rglob("encoder_taps_mixed_int8_fp16w.onnx")), None)      # absent in a `get_models.py --cpu` folder
        cpu_model = next(iter(self.models.rglob("encoder_taps_cpu.onnx")), None)                  # its int8 form: faster and lighter on a CPU
        self.gpu_enc = (self.dev.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers()      # pip install onnxruntime-gpu
                        and (shipped is not None or cpu_model is None))
        o1 = ort.SessionOptions(); o1.intra_op_num_threads = 1; o1.inter_op_num_threads = 1; o1.log_severity_level = 3      # the decoder, joiner and voice detector are tiny: one thread beats thread hand-offs
        self._mk = lambda f, gpu=False: ort.InferenceSession(str(self.find(f)), o if gpu else o1, providers=[("CUDAExecutionProvider", CUDA_OPTIONS), "CPUExecutionProvider"] if gpu and self.gpu_enc else ["CPUExecutionProvider"])
        self.vad_sess = ort.InferenceSession(str(_asset("silero_vad_16k_op15.onnx")), o1, providers=["CPUExecutionProvider"])
        with open(_asset("tokens.txt"), encoding="utf8") as fh:
            self.vocab = [ln.rstrip("\n").rsplit(" ", 1)[0] for ln in fh]
        self.dec, self.joi = self._mk("decoder.int8.onnx"), self._mk("joiner.int8.onnx")
        self.graph_enc = False
        gpu_model = next(iter(self.models.rglob("encoder_taps_gpu.onnx")), None)
        if self.gpu_enc and gpu_model is not None and not os.environ.get("VESPER_NO_GRAPH"):       # 560 ms chunks as one recorded CUDA graph; other lengths run on the CPU copy of the encoder (GPU memory stays low)
            try:
                from vesper_graph_encoder import GraphEncoder
                self.enc = GraphEncoder(gpu_model, lambda: ort.InferenceSession(str(self.find("encoder_taps_mixed_int8_fp16w.onnx")), o, providers=["CPUExecutionProvider"]))
                self.graph_enc = True
            except Exception as e:
                warnings.warn(f"the CUDA-graph encoder could not load ({type(e).__name__}: {e}); using the plain GPU encoder", RuntimeWarning, stacklevel=2)
        if not self.graph_enc:
            use_cpu_model = not self.gpu_enc and cpu_model is not None
            self.enc = self._mk("encoder_taps_cpu.onnx" if use_cpu_model else "encoder_taps_mixed_int8_fp16w.onnx", gpu=True)      # gpu=True: the multithreaded options
        self.turn = Turn(self.find("vesperturn_int8.pt"), self.dev)
        self.turn.threads = 1 if self.dev.startswith("cuda") else min(2, o.intra_op_num_threads)     # 2 is as fast as more on these small matrices and uses far less CPU
        self.voc = VocalizationReader.from_package(self.find("vespervocalization_int8.pt")) if vocalization else None
        self.scorer = SendScorer(torch.load(self.find("vespersend.pt"), map_location="cpu", weights_only=True))          # the send policy's small networks, on the CPU
        self.agent_slot = self.scorer.meta.get("side") == "agent"                # whether the turn model is told when your agent is talking (the tts_playing flag)
        self.int_theta = float(self.scorer.meta["int_theta"])
        self.turn.int_source = self.scorer.meta.get("int_source", "head")
        self.phases = tuple(phases)
        self._check_versions()
        self.gpu_enc = self.enc.get_providers()[0] == "CUDAExecutionProvider"       # onnxruntime lists CUDA as available even when cuDNN / CUDA DLLs are missing and then falls back to the CPU on its own: report what really loaded
        if self.dev.startswith("cuda") and not self.gpu_enc:
            why = ("this folder holds only the CPU encoder: run get_models.py without --cpu" if shipped is None and cpu_model is not None else
                   "the CPU-only onnxruntime is installed: pip uninstall onnxruntime && pip install -r requirements-gpu.txt (onnxruntime-gpu)" if "CUDAExecutionProvider" not in ort.get_available_providers()
                   else "onnxruntime-gpu is installed but CUDA / cuDNN failed to load (it needs CUDA 12.x and cuDNN 9; import torch before onnxruntime so its DLLs are found)")
            if device == "cuda":                                           # asked for the GPU explicitly: fail instead of running slowly
                raise RuntimeError("device='cuda' but the encoder cannot use the GPU: " + why)
            warnings.warn("the encoder runs on the CPU (the heads use the GPU): " + why, RuntimeWarning, stacklevel=2)
        self.info = f"turn head on {self.dev}, encoder on {'GPU' if self.gpu_enc else 'CPU'}{' (CUDA graph)' if self.graph_enc else ''} ({o.intra_op_num_threads} threads)"
        if warmup:
            self.warmup()

    def warmup(self):
        """push 2.5 s of a synthetic tone through a throw-away stream: moves one-time initialisation (CUDA context, ONNX kernels, allocator) out of the first real chunk. Leaves no state behind"""
        t = np.arange(int(2.5 * 16000)) / 16000.0
        x = (0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        s = Stream(self, "balanced", standby=None)
        for k in range(0, len(x), 4480):
            s.push(x[k:k + 4480])
        s.finish()

    def _check_versions(self):
        """every VesperASR model file stores its model version; warn (do not fail) when a folder holds others"""
        import torch
        seen = {"vesperturn_int8.pt": str(self.turn.meta.get("version", "unknown"))}              # the turn bundle is already loaded
        for f in ("vespersend.pt",) + (("vespervocalization_int8.pt",) if self.voc else ()):
            try:
                seen[f] = str(torch.load(self.find(f), map_location="cpu", weights_only=True).get("meta", {}).get("version", "unknown"))
            except Exception:                                                  # an unreadable meta block never stops the runtime
                seen[f] = "unknown"
        bad = {f: v for f, v in seen.items() if v != MODELS_VERSION}
        if bad:
            warnings.warn(f"vesperasr {__version__} runs the {MODELS_VERSION} model files but " + ", ".join(f"{f} is {v}" for f, v in bad.items()) + ": download them again with get_models.py.", RuntimeWarning, stacklevel=3)

    def stream(self, preset="balanced", fast=True, fast_margin=None, standby=4.0, duck=False, duck_after=0.06, duck_release=0.4, history_s=30.0, policy="adaptive", eot_threshold=None, **policy_kw):
        """preset: "balanced" (default) or another eagerness: "instant" / "snappy" / "careful" / "patient". price=, threshold=, reply_price=, reply_threshold=, send_now= override single numbers of it (vesper_send_policy.SendPolicy).
        policy: "adaptive" (default: the send policy above, sends early and commits separately) or "threshold": the turn is complete at the first silent frame where the
        end-of-turn probability reaches eot_threshold (default vesper_send_policy.EOT_THRESHOLD); Send and Commit then come together, and presets do not apply.
        fast: judge the transcript complete from a probe of the still-filling encoder chunk instead of waiting for the chunk to close (about 0.4 s sooner).
        fast_margin: seconds of audio past the user's last voiced frame the probe must have seen (default 0: send as soon as the policy fires; the last word or two may be less accurate. 0.16 trades about 140 ms for a more accurate tail)
        duck: emit `Duck` / `Unduck` events so you can lower your TTS volume when the user starts making sound over the agent and restore it if they do not interrupt. Off by default.
        duck_after: seconds of user voice (while the agent speaks) before `Duck` (default 0.06). duck_release: seconds of user silence before `Unduck` (default 0.4)
        history_s: how many seconds of the per-frame outputs (`risk`, `why`, `hazards`, `acts`) the stream keeps, so a long call uses flat memory (default 30; None keeps all). Indices stay absolute: `risk[-1]` is the latest"""
        return Stream(self, preset, fast=fast, fast_margin=fast_margin, standby=standby, duck=duck, duck_after=duck_after, duck_release=duck_release, history_s=history_s,
                      policy=policy, eot_threshold=eot_threshold, **policy_kw)

    def transcribe(self, audio, preset="balanced", **kw):
        """offline: run a whole recording through a fresh stream and return `Transcription(text, words, events)`: the same words and events as pushing it live, as fast as the hardware computes.
        audio: a path to a 16 kHz mono wav/flac or a mono 16 kHz array (float -1..1 or int16). preset and the keywords are those of `stream()`"""
        if isinstance(audio, (str, Path)):
            import soundfile as sf
            if not Path(audio).is_file():
                raise FileNotFoundError(f"audio file not found: {audio}")
            if sf.info(audio).samplerate != 16000:
                raise ValueError(f"{audio} is {sf.info(audio).samplerate} Hz: resample to 16 kHz first")
            audio = sf.read(audio, dtype="float32")[0]
        audio = _block(audio, "user")
        s = self.stream(preset, **kw)
        ev = []
        for k in range(0, len(audio), 8960):
            ev += s.push(audio[k:k + 8960])
        ev += s.finish()
        words = [e for e in ev if isinstance(e, Word)]
        return Transcription(" ".join(w.text for w in words), words, ev, " ".join(w.punctuated for w in words))


INT_GATE = 8                                            # barge-in: the interruption output at or above the policy file's point while the user has been voiced for 8 frames (0.16 s)
SPEECH = 128                                             # Silero probability (x255) at or above which a frame counts as speech for the send policy
WARM_CHUNKS = 8                                          # skipped chunks replayed through the encoder on waking: about the length of its attention cache
RESUME_FRAMES = 8                                        # voiced frames (160 ms) in a row that count as the user resuming after a send
MARGIN_S = 0.16                                          # committed path: a send waits for an encoder release that ends at least this long after the user's last voiced frame
MARGIN_FAST = 0.0                                        # fast path: a probe that saw audio up to this long after the user's last voiced frame is enough (probes only run while a send is otherwise due)


MAX_SAMPLE = 100.0                                       # full scale is 1; beyond this the input is broken and would overflow the features


def _block(x, name):
    """validate and normalise one audio block to a 1-D float32 array"""
    x = np.asarray(x)
    if x.ndim == 2 and 1 in x.shape:
        x = x.reshape(-1)
    if x.ndim != 1:
        raise ValueError(f"{name} audio must be mono (1-D, or (n, 1)); got shape {x.shape}: pick or mix one channel first")
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype.kind != "f":
        raise TypeError(f"{name} audio must be float (-1..1) or int16, got {x.dtype}")
    else:
        x = x.astype(np.float32, copy=False)
    if len(x) and not (np.abs(x) <= MAX_SAMPLE).all():          # also false for NaN
        x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -MAX_SAMPLE, MAX_SAMPLE)
    return np.ascontiguousarray(x)


class Chan:
    """the user's channel: voice detector, 80-bin mel, and the Nemotron encoder (with its decode)"""

    def __init__(self, rt, standby=None):
        self.mel128, self.vad, self.mel80 = Mel128(), Vad(rt.vad_sess), Mel80()
        self.bb = Backbone((rt.enc, rt.dec, rt.joi), rt.prompt, decode=True, keep_tap9=rt.voc is not None)
        self.last_act = -1e9; self._eb = np.zeros(0, np.float32); self._nf = 0.002; self._nv = 0
        if standby:
            self.bb.gate = lambda a, b: True if self.last_act >= b - 0.01 or self.last_act >= a else (None if self.last_act >= a - standby else False)
        self.ph = [(p, Mel128(), Backbone((rt.enc, rt.dec, rt.joi), rt.prompt, decode=False, keep_tap9=False)) for p in rt.phases if p]    # extra encoder passes on delayed audio
        self.bbs = [self.bb] + [b for _, _, b in self.ph]
        self.m80, self.v = Hist(), Hist(); self.n = 0

    def push(self, x):
        x = np.asarray(x, np.float32)
        for p, m, b in self.ph:
            b.push(m.push(np.concatenate([np.zeros(p * 1280, np.float32), x]) if self.n == 0 else x))
        self.n += len(x)
        v = self.vad.push(x); self.v += v; self.m80 += self.mel80.push(x)
        self._activity(x, v)
        self.bb.push(self.mel128.push(x))

    def _activity(self, x, v):
        """time of the last sound: Silero (p >= 0.1) or a rise over the noise floor (Silero misses whispers)"""
        self._eb = np.concatenate([self._eb, x])
        for p in v:
            blk, self._eb = self._eb[:512], self._eb[512:]; self._nv += 1
            e = float(np.sqrt(np.mean(blk * blk)))
            if e > max(2.0 * self._nf, 0.0015) or p >= 13:
                self.last_act = self._nv * 0.032
            self._nf = 0.9 * self._nf + 0.1 * e if e < self._nf else self._nf * 1.0005 + 1e-7

    def finish(self):
        self.bb.push(self.mel128.flush(), final=True, dur_s=self.n / 16000.0)
        for p, m, b in self.ph:
            b.push(m.flush(), final=True, dur_s=(self.n + p * 1280) / 16000.0)

    def codes(self):
        """per encoder pass, the tap codes as a `Frames` window: absolute frame indices, only the recent chunks are held"""
        return [Frames(np.concatenate(b.codes.a) if b.codes.a else np.zeros((0, 256), np.int8), b.fo) for b in self.bbs]

    def trim(self, keep_frame, keep_vad):
        for b in self.bbs:
            b.trim(keep_frame)
        self.m80.trim(keep_vad[0]); self.v.trim(keep_vad[1])


def _policy(scorer, kind, preset, eot_threshold, overrides):
    """the stream's turn policy: "adaptive" (SendPolicy with a preset) or "threshold" (ThresholdPolicy)"""
    if kind == "adaptive":
        if eot_threshold is not None:
            raise ValueError("eot_threshold only applies with policy='threshold'")
        return SendPolicy(scorer, preset, **overrides)
    if kind == "threshold":
        if preset != "balanced" or overrides:
            raise ValueError("policy='threshold' takes eot_threshold only: presets and their settings belong to policy='adaptive'")
        return ThresholdPolicy(scorer, EOT_THRESHOLD if eot_threshold is None else eot_threshold)
    raise ValueError(f"policy must be 'adaptive' or 'threshold', got {kind!r}")


class Stream:
    """One conversation. `push(user)`: the user's audio; set `tts_playing` while your TTS plays so the heads know when the agent speaks.

    Events come out in stream-time order as the audio is pushed:
      Word       a word, once the next word has started (or at a send / the end of the stream)
      Send       the user is probably done AND the ASR has released everything they said: start the LLM (and TTS) now. Wasted sends are cheap by design
      Transcript the text of that turn, whisper reading included, right after the Send
      Commit     the send is confirmed: let the work out. It follows the Transcript at once or a little later, as the preset decides
      Cancel     the user went on after a send: drop the work; the next Transcript carries the whole turn
      Interrupt  the user talks over the agent: stop the TTS
      Duck, Unduck  only with stream(duck=True): the user made a sound over the agent, lower your TTS volume / they stopped without interrupting, restore it
    The end of the audio counts as the end of the turn: `finish()` sends whatever is pending.
    """

    def __init__(self, rt, preset="balanced", fast=True, fast_margin=None, standby=4.0, duck=False, duck_after=0.06, duck_release=0.4, history_s=30.0, policy="adaptive", eot_threshold=None, **policy_kw):
        for name, value in (("duck_after", duck_after), ("duck_release", duck_release), ("fast_margin", fast_margin), ("standby", standby), ("history_s", history_s)):
            if value is None and name in ("fast_margin", "standby", "history_s"):          # None: the default, off, or keep everything
                continue
            if not (isinstance(value, (int, float, np.number)) and math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite number of seconds, 0 or more; got {value!r}")
        self._lock, self._failed = threading.Lock(), None
        self.duck = bool(duck); self._duck_n = max(1, round(duck_after / FR)); self._duck_rel = max(1, round(duck_release / FR)); self.ducked = False; self._duck_block = False; self._quiet = 0
        self.rt = rt; self._tstate = rt.turn.new_state(); self.closed = False; self.standby = bool(standby); self.standby_frames = 0; self.fast = fast; self.margin = MARGIN_FAST if fast_margin is None else float(fast_margin); self._covered = -1; self.probes = 0; self._tail = None
        self.user = Chan(rt, standby)
        self.policy = _policy(rt.scorer, policy, preset, eot_threshold, policy_kw)
        self.agent_v = Hist()                                         # per voice-detector step (32 ms): was the agent talking
        self.struct = Struct(); self.t = 0
        self.tail = TailProbes()
        self.words = WordStream(rt.vocab); self.queue = []; self._ntok = 0; self.utt = []; self.sent_utt = []
        self.vs, self.va = Hist(strict=False), Hist(strict=False)                     # vocalization frame score / attention per encoder frame (user channel)
        self.agent_spoke = False; self._live = False; self._send_t = -1e9; self._stale_t = -1e9
        self.tts_playing = False                      # set True while your agent's voice is playing (its playing state, or a voice detector on the TTS audio): Interrupt and ducking need it
        self._int_on = False; self.voiced = 0; self.last_voiced = -1; self._recent = collections.deque(maxlen=150)   # speech flags of the last 3 s
        self.acts = Hist(strict=False)                                # per 20 ms frame: dialogue-act reading, (16,) = 4 groups x [turn, backchannel, floor_take, no_floor_take]
        self.hazards = Hist(strict=False)                             # per 20 ms frame: [end of turn, 0, barge-in, take-over] of the user, (4,)
        self.risk = Hist(strict=False)                                # per 20 ms frame: the reply policy's risk that the user goes on (1 while they speak and in the first 0.16 s of a pause; policy='threshold': 1 - the end-of-turn probability)
        self.why = Hist(strict=False)                                 # per 20 ms frame: (4,) finished / finished then added more / mid-thought / trailed off
        self._keep = None if history_s is None else max(int(round(history_s / FR)), 150)     # per-frame outputs kept (frames); everything the decisions read is bounded separately

    def act(self, frame=-1, speaker=0, at="end"):
        """the turn head's dialogue-act reading at a 20 ms frame (default the latest), as {turn, backchannel, floor_take, no_floor_take}. Informational"""
        return dialogue_act(self.acts[frame], speaker, at)

    @property
    def open_word(self):
        """the word the ASR is still spelling out (not yet closed by the next word), or ''"""
        return self.words.cur[0] if self.words.cur else ""

    @property
    def vad_prob(self):
        """latest Silero speech probability of the user channel (0 to 1) and the stream time it describes"""
        v = self.user.v
        return (v[-1] / 255.0, len(v) * 0.032) if v else (0.0, 0.0)

    def _duck_step(self, t_s, speaking, interrupted):
        """Duck when the user has been voiced for `duck_after` while the agent speaks; Unduck after `duck_release` of user silence or when the agent stops. An Interrupt ends the duck without an Unduck (you stop the TTS) and blocks a new one until the user has been quiet"""
        self._quiet = 0 if self.voiced else self._quiet + 1
        if interrupted:
            self.ducked = False; self._duck_block = True
        elif self._quiet >= self._duck_rel:
            self._duck_block = False
        if self.ducked:
            if not speaking or self._quiet >= self._duck_rel:
                self.ducked = False; return [Unduck(t_s)]
        elif speaking and not self._duck_block and self.voiced >= self._duck_n:
            self.ducked = True; return [Duck(t_s)]
        return []

    def _vocal_frames(self):
        bb = self.user.bb
        while bb.tap9:
            a, b = self.rt.voc.frame_scores(bb.tap9.pop(0)); self.vs += list(a); self.va += list(b)

    def _word(self, w, ext=None):
        text, a, b, rel, written = w
        vs, va = ext if ext else (self.vs, self.va)
        hi = min(b + 2, len(vs)); sv, sa = np.asarray(vs[a:hi]), np.asarray(va[a:hi])
        logit = float(pool_word_logits(sv, sa, [list(range(len(sv)))])[0]) if len(sv) else 0.0
        score = 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0))) if self.rt.voc else 0.0
        word = Word(text, a * 0.08, (b + 1) * 0.08, rel, score, written)
        self.utt.append((word, logit)); return word

    def push(self, user):
        """the user's audio, mono 16 kHz, any block length, including empty; returns the events that became due.
        float32/float64 in -1..1 as is; int16 is scaled by 1/32768; (n, 1) arrays are squeezed. Stereo, other sample types or a push after `finish()` raise (a wrong sample rate cannot be detected: resample to 16 kHz first). NaN and inf are treated as silence, and values far outside full scale are clipped"""
        if self.closed:
            raise RuntimeError("this Stream has finished: open a new one with rt.stream() for the next conversation")
        user = _block(user, "user")
        if not len(user):
            return []
        with self._exclusive():
            events = []
            for start in range(0, len(user), MAX_PUSH):
                self.user.push(user[start:start + MAX_PUSH])
                self._mark_agent()
                events += self._advance()
            return events

    def _mark_agent(self):
        """record whether the agent was talking during the voice-detector steps just added"""
        level = 255 if (self.tts_playing and self.rt.agent_slot) else 0
        self.agent_v += [level] * (len(self.user.v) - len(self.agent_v))

    @contextlib.contextmanager
    def _exclusive(self):
        """one caller at a time, and no reuse after an error: a half-advanced stream would give wrong results without saying so"""
        if self._failed is not None:
            raise RuntimeError(f"this Stream stopped after an earlier error ({self._failed}): open a new one with rt.stream()")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("a Stream takes one call at a time: give each thread or call its own rt.stream()")
        try:
            yield
        except BaseException as error:
            self._failed = f"{type(error).__name__}: {error}"
            raise
        finally:
            self._lock.release()

    def finish(self):
        """end of the audio: the turn is over. Sends whatever the user said that no live send covers yet, if they spoke in the last 3 s"""
        if self.closed:
            return []                                                # finishing twice is harmless
        with self._exclusive():
            return self._finish()

    def _finish(self):
        self.closed = True
        self.user.finish()
        self._mark_agent()
        ev = self._advance(final=True)
        self._feed(float("inf"), ev)
        if not self._live and sum(self._recent) >= 8:               # end-of-stream flush: voiced >= 160 ms in the last 3 s and no live send
            self._send(self.user.n / 16000.0, float(self.risk[-1]) if self.risk else 1.0, "end of stream", ev, self.t - 1)
            if self._live:
                ev.append(Commit(self.user.n / 16000.0, self._why(self.t - 1)))
        else:
            ev += [self._word(w) for w in self.words.close()]
        return ev

    def _ready(self, t):
        kv = max(int(math.floor((t + 1) * FR / 0.032 + 1e-9)) - 1, 0)
        nch = int(math.floor((t + 1) * FR / CHUNK_S + 1e-9)); c = self.user
        return (len(c.m80) > t and len(c.v) > kv and len(c.bb.codes) >= nch and
                all(len(b.codes) >= int(math.floor(((t + 1) * FR + p * 0.08) / CHUNK_S + 1e-9)) for (p, _, b) in c.ph))

    def _feed(self, t_s, ev):
        """admit the ASR pieces whose chunk was released by stream time t_s"""
        while self.queue and self.queue[0][2] <= t_s + 1e-9:
            if self.queue[0][1] <= self._covered:               # a send already carried this piece from a probe
                del self.queue[0]; continue
            n = 1
            while n < len(self.queue) and self.queue[n][2] == self.queue[0][2]:
                n += 1
            _, closed = self.words.feed(self.queue[:n]); del self.queue[:n]
            ev += [self._word(w) for w in closed]

    def _asr_ready(self, t_s):
        """the encoder has released a chunk that ends MARGIN_S or more after the user's last voiced frame, so the ASR has emitted everything they said"""
        if self.last_voiced < 0:
            return False
        rel = self.user.bb.release; ls = (self.last_voiced + 1) * FR + MARGIN_S
        k = bisect.bisect_left(rel.a, ls - 1e-9)                      # in the retained part: a last word older than that has long been released
        return k < len(rel.a) and rel.a[k] <= t_s + 1e-9

    def _advance(self, final=False):
        ev = []; bb = self.user.bb
        self._vocal_frames()
        self.queue += bb.tokens[self._ntok:]; self._ntok = len(bb.tokens)
        while self._ready(self.t):
            n = 1
            while n < 28 and self._ready(self.t + n):
                n += 1
            ts = list(range(self.t, self.t + n))
            kv = [max(int(math.floor((t + 1) * FR / 0.032 + 1e-9)) - 1, 0) for t in ts]
            M = np.stack([np.stack(self.user.m80[self.t:self.t + n]), np.zeros((n, 80), np.uint8)])
            Vd = np.zeros((n, 2), np.uint8); Vd[:, 0] = [self.user.v[k] for k in kv]
            Vd[:, 1] = [self.agent_v[k] for k in kv]                                  # voice activity of the agent only (never its audio, never the microphone)
            stf = np.stack([self.struct.step(Vd[i, 0], Vd[i, 1]) for i in range(n)])
            cu = self.user.codes(); nem = np.stack([nem_features([[cu[i]] for i in range(len(self.rt.phases))], t, self.rt.phases) for t in ts])
            nch = int(math.floor((self.t + n) * FR / CHUNK_S + 1e-9)); fl = self.user.bb.skip_flags
            if (self.standby and nch >= 1 and nch <= len(fl) and fl[nch - 1] and fl[max(nch - 2, 0)] and self.user.last_act < self.t * FR - 0.1
                    and (not self._live or self.t * FR - self._send_t > self.policy.cap_s)
                    and not (self.rt.agent_slot and Vd[:, 1].any())):                  # while the agent talks the turn model keeps listening: it reads when the agent spoke
                self.standby_frames += n                                          # standby: nothing to hear, the turn head sleeps too
                haz, acts, sig, why = np.zeros((n, 4), np.float32), np.zeros((n, 16), np.float32), None, np.zeros((n, 4), np.float32)
            else:
                fr, pr = self.tail.inputs(ts, Vd[:, 0] > 127, cu[0], self.user.bb)
                haz, acts, sig, why = self.rt.turn.step(M, Vd, stf, nem, self._tstate, fr, pr)
            self.hazards += list(haz); self.acts += list(acts); self.why += list(why)
            for i, t in enumerate(ts):
                self._frame(t, Vd[i], haz[i], None if sig is None else sig[i], ev)
            self.t += n
        self._trim()
        return ev

    def _trim(self):
        """drop what no later step reads, so memory and the cost of a push stay flat however long the conversation runs (results are unchanged: nothing dropped is ever read again)"""
        u = self.user; bb = u.bb
        pend = [self.words.cur[1]] if self.words.cur else []
        pend += [q[1] for q in self.queue]
        pend += [t[1] for t in bb.tokens[self._ntok:]]
        bb.tokens.trim(self._ntok)
        keep_v = min(len(self.vs) - 250, *pend) if pend else len(self.vs) - 250     # a word is pooled over its own frames: keep 20 s, or back to the oldest word not yet emitted
        if self._covered >= 0:
            keep_v = min(keep_v, self._covered + 1 - 250)
        keep_v = max(keep_v, len(self.vs) - 1500)                                     # but never more than 2 min, however long a word stays open
        self.vs.trim(keep_v); self.va.trim(keep_v)
        kv = max(int(math.floor(self.t * FR / 0.032)) - 8, 0)
        u.trim(7 * len(bb.codes) - 24, (self.t - 8, kv))
        self.agent_v.trim(kv)
        if self._keep is not None:
            for h in (self.acts, self.hazards, self.risk, self.why):
                h.trim(len(h) - self._keep)

    def _why(self, frame):
        if not 0 <= frame < len(self.why):
            return None
        return dict(zip(("finished", "added_more", "mid_thought", "trailed_off"), (float(x) for x in self.why[frame])))

    def _send(self, t_s, risk, reason, ev, frame, probe=None):
        """the user's turn is judged over: close the open word, emit Send and the turn's Transcript"""
        self._feed(float("inf") if reason == "end of stream" else t_s, ev)
        ext = None
        if probe is not None:                                       # the words the still-filling chunk already holds
            if probe.tokens:
                if self.rt.voc:
                    a, b = self.rt.voc.frame_scores(probe.tap9)
                    ext = (self.vs.with_tail(probe.frame0, a), self.va.with_tail(probe.frame0, b))
                _, closed = self.words.feed(probe.tokens)
                ev += [self._word(w, ext) for w in closed]
        ev += [self._word(w, ext) for w in self.words.close()]
        items, self.utt = self.utt, []
        if not items:                                               # no words to send: leave the decision open
            self.policy.retract()
            return
        if probe is not None:                                       # the probed range belongs to this turn: the closing decode of that chunk must not re-emit it
            self._covered = max(self._covered, probe.frame0 + probe.n - 1)
        self._live = True; self._sent_lv = self.last_voiced; self._send_t = self._stale_t = t_s; self.sent_utt = items; self.agent_spoke = False
        ev.append(Send(t_s, risk, reason, self.act(frame) if self.acts else None, self._why(frame)))
        words = [dict(text=w.text, start=w.start, end=w.end) for w, _ in items]; logits = np.array([l for _, l in items])
        voc = self.rt.voc
        ev.append(Transcript(t_s, t_s, " ".join(w.text for w, _ in items), voc.utterance(logits, words) if voc else None, voc.segments(logits, words) if voc else [],
                             [w for w, _ in items], " ".join(w.punctuated for w, _ in items)))

    def _resumed(self, t_s, ev):
        """speech or words after a send. Within the 3 s the risk covers it is the same turn going on (Cancel; the next transcript holds the whole turn); later it is a new turn"""
        old = self.sent_utt; self._live = False; self.sent_utt = []
        if t_s - self._send_t <= self.policy.cap_s:
            ev.append(Cancel(t_s, self.policy.was_committed))
            if not self.agent_spoke:
                self.utt = old + self.utt
                self._stale_t = -1e9                                  # the merged turn holds everything up to now

    def _frame(self, t, vad, p, sig, ev):
        t_s = (t + 1) * FR
        speech = vad[0] >= SPEECH
        self._recent.append(speech)
        if speech:
            self.last_voiced = t
        self._feed(t_s, ev)
        if self.utt or self.words.cur:                                 # the ASR heard words: the user spoke up to the last word's end, whatever the voice detector says (it misses whispers)
            lim = max(self._stale_t, (self._sent_lv + 1) * FR + 0.3 if self._live else -1e9)   # a word that ended before the last send went out belongs to the sent turn (a late piece of its last word), even after the user has started again
            act = self.user.last_act                                   # words with no sound near them are the ASR hallucinating on silence or room noise: drop them, never send them
            self.utt = [(w, l) for w, l in self.utt if w.end > lim and act >= w.end - 1.0]
            last = max([0.0] + [w.end for w, _ in self.utt] + ([(self.words.cur[2] + 1) * 0.08] if self.words.cur and act >= (self.words.cur[2] + 1) * 0.08 - 1.0 else []))
            if last <= lim:
                last = 0
            if last > 0:
                self.last_voiced = max(self.last_voiced, int(last / FR) - 1)
                if self._live:                                         # after a send: the user went on
                    self.policy.resume(t - self.last_voiced - 1); self._resumed(t_s, ev)
        speaking = bool(self.tts_playing)
        if speaking:
            self.agent_spoke = True
        self.voiced = self.voiced + 1 if speech else 0
        above = float(p[2]) >= self.rt.int_theta and self.voiced >= INT_GATE
        fired = bool(above and not self._int_on and speaking)
        if fired:                                                    # barge-in: INT fires while the agent is speaking
            ev.append(Interrupt(t_s, self.act(t, 0, "onset")))
        self._int_on = above
        if self.duck:
            ev += self._duck_step(t_s, speaking, fired)
        ready = self._asr_ready(t_s); pr = None
        if self.fast and not ready and not speech and self.last_voiced >= 0 and self.policy.would_send(sig):
            pr = self.user.bb.probe(t_s); self.probes += 1
            ready = pr is not None and pr.covers >= (self.last_voiced + 1) * FR + self.margin - 1e-9
        now_on = sig is not None and float(sig[9]) > self.rt.scorer.theta          # the turn model reads "the user is still talking"
        d = self.policy.step(sig, now_on or (speech and not (self.policy.sent and self.voiced < RESUME_FRAMES)), ready)   # the voice detector also holds everything back while it hears speech; right after a send a blip of it (breath, click) is not the user going on; words from the ASR still are
        risk = self.policy.risk; self.risk.append(risk)
        if d.action == "cancel" and self._live:
            self._resumed(t_s, ev)
        elif d.action == "send":
            self._send(t_s, risk, d.reason, ev, t, pr if (pr is not None and not self._asr_ready(t_s)) else None)
            if d.commit and self._live:
                ev.append(Commit(t_s, self._why(t)))
        elif d.action == "commit" and self._live:
            ev.append(Commit(t_s, self._why(t)))


def main(argv=None):
    """python vesperasr.py MODELS AUDIO.wav [--preset balanced | --threshold 0.5]: stream a recording through the runtime and print the events"""
    import argparse
    import sys
    import soundfile as sf
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("models", help="folder holding the release files"); ap.add_argument("audio", help="the user's speech, 16 kHz mono wav/flac")
    ap.add_argument("--preset", help="send behaviour: instant / snappy / balanced (default) / careful / patient")
    ap.add_argument("--threshold", type=float, metavar="P", help="hold / complete instead: the turn ends where the end-of-turn probability reaches P (presets do not apply)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--gpu", action="store_true", help="force the GPU (the default picks it when torch sees one)")
    where.add_argument("--cpu", action="store_true", help="force the CPU")
    a = ap.parse_args(argv)
    if a.threshold is not None and a.preset is not None:
        ap.error("--threshold replaces the presets: give one or the other")
    if not Path(a.audio).is_file():
        ap.error(f"{a.audio}: no such file")
    info = sf.info(a.audio)
    if info.samplerate != 16000 or info.channels != 1:
        ap.error(f"{a.audio} is {info.samplerate} Hz with {info.channels} channel(s): a 16 kHz mono file is needed")
    try:
        whisper = any(Path(a.models).rglob("vespervocalization_int8.pt"))       # the whisper head is optional
        rt = VesperASR(a.models, device="cuda" if a.gpu else "cpu" if a.cpu else "auto", vocalization=whisper)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        sys.exit(str(error))
    kw = dict(policy="threshold", eot_threshold=a.threshold) if a.threshold is not None else {}
    for e in rt.transcribe(a.audio, a.preset or "balanced", **kw).events:
        print(_fmt(e))


def _fmt(e):
    if isinstance(e, Word):
        return f"{e.start:7.2f} word       {e.text}"
    if isinstance(e, Transcript):
        tail = f"  {e.whisper.label} (whispered share {e.whisper.whispered_share:.2f})" if e.whisper else ""
        return f"{e.ready:7.2f} transcript {e.text!r}{tail}"
    if isinstance(e, Send):
        return f"{e.t:7.2f} send       risk {e.risk:.2f} ({e.reason})"
    return f"{e.t:7.2f} {type(e).__name__.lower()}"


if __name__ == "__main__":
    main()
