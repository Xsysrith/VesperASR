"""When to give the user's words to the LLM and when to start talking, from the decision branch's own outputs.

Silence is counted from the branch's speaking-now output (it reads "still talking" at or above 0.7), so the count starts about when the
user stopped, not when a voice detector notices. Two stages for every pause:

  send     hand the words to the LLM. A small network turns the branch's outputs and the silence so far into a per-frame chance of sending
           for a given price of waiting; the send fires once the chance accumulated since the pause began reaches the preset's threshold.
  commit   start talking ("reply"). Either of two rules (the preset's own):
             considerate  a second network gives a per-frame chance that now is a good time to answer, graded by how long people wait;
                          the commit fires once the chance accumulated since the pause began reaches the preset's threshold (default)
             risk         a third network gives the risk that the user is about to go on; the commit fires at the first frame with
                          risk <= eps + ramp * seconds of silence

Neither can happen before 0.16 s of silence (the bundle's `floor_quiet`, 8 frames), and both happen at 3 s of silence at the latest. A commit that fires before the send also
sends. If the user speaks again after a send, it is cancelled. The five presets (instant, snappy, balanced, careful and patient) were fitted on held-out conversations.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

FRAME_S = 0.02
CAP_FRAMES = 150                  # 3 s of silence: whatever is pending goes out
MISS_FRAMES = 75                  # the outcome output was taught on the first 1.5 s of a pause only
SIGNALS = ("br_eot", "eot_why", "x_finished", "x_done", "risk_new", "risk_new1", "go_patient", "go_quick", "when", "now", "risk")
BR_EOT = SIGNALS.index("br_eot")
EOT_THRESHOLD = 0.5               # ThresholdPolicy default: the end-of-turn threshold declared for TurnBench (0.501); held-out conversations pick the same


@dataclass
class Decision:
    action: str = "none"          # "none" | "send" | "commit" | "cancel"
    silence_s: float = 0.0
    reason: str = ""
    commit: bool = False          # on "send": the commit condition already holds at this frame


def _stack(states):
    """the seeds of one network as stacked weights, so all of them run in one pass"""
    return [(torch.stack([s[f"{i}.weight"] for s in states]), torch.stack([s[f"{i}.bias"] for s in states])[:, None, :]) for i in (0, 2, 4)]


def _run(net, x):
    h = x.expand(net[0][0].shape[0], -1, -1)
    for j, (w, b) in enumerate(net):
        h = torch.matmul(h, w.transpose(1, 2)) + b
        if j < 2:
            h = F.gelu(h)
    return h[..., 0]


class SendScorer:
    """the networks of one policy bundle (what 540_export_policy.py saved): the reply networks shared by all presets and each preset's hand-off networks"""
    def __init__(self, bundle):
        self.names = tuple(bundle["names"]); self.theta = float(bundle["theta"]); self.floor_quiet = int(bundle["floor_quiet"])
        self.presets = {k: dict(v) for k, v in bundle["presets"].items()}
        self.meta = dict(bundle.get("meta", {}))
        self.reply = _stack(bundle["reply"]) if bundle.get("reply") else None; self.considerate = _stack(bundle["considerate"])
        self.hand = {(k, kind): _stack(d["send_nets"]) for k, v in self.presets.items() for kind, d in v.items()}
        self.outcome = self.names.index("br_eot")
        self.index = [SIGNALS.index(n) if n in SIGNALS else None for n in self.names]      # position of each input in the stream of signals; None = computed here

    def features(self, sig, quiet, when_done):
        """sig: the (len(SIGNALS),) numbers of this frame; quiet: silent frames so far; when_done: chance the considerate time has passed (accumulated)"""
        s = quiet * FRAME_S
        cols = [s / 1.5 - 1.0, float(np.log(s + 0.05))]
        for name, j in zip(self.names, self.index):
            v = when_done if j is None else float(sig[j])
            miss = name == "br_eot" and quiet >= MISS_FRAMES
            p = min(max(0.5 if miss else v, 1e-4), 1 - 1e-4)
            cols.append(float(np.log(p / (1 - p))) / 3.0)
            if name == "br_eot":
                cols.append(1.0 if miss else 0.0)
        return torch.tensor([[cols]], dtype=torch.float32)

    @torch.no_grad()
    def hand_off(self, preset, kind, x, price):
        k = torch.full((1, 1, 1), float(np.log(price / 0.5)))
        return float(torch.sigmoid(_run(self.hand[(preset, kind)], torch.cat([x, k], -1)) - 3.0).mean())

    @torch.no_grad()
    def risk(self, x):
        return float(torch.sigmoid(_run(self.reply, x)).mean())

    @torch.no_grad()
    def considerate_chance(self, x, price):
        k = torch.full((1, 1, 1), float(np.log(price / 0.5)))
        return float(torch.sigmoid(_run(self.considerate, torch.cat([x, k], -1)) - 3.0).mean())


class SendPolicy:
    """one decision per silence. Call `step` once per 20 ms frame"""
    def __init__(self, scorer, preset="balanced", reply="considerate", cap_s=3.0, **overrides):
        self.scorer = scorer
        self.cap_s = float(cap_s)
        self.kind = reply
        self.set_preset(preset)
        for k, v in overrides.items():
            if v is not None:
                if k not in ("price", "threshold", "eps", "ramp", "reply_price", "reply_threshold"):
                    raise TypeError(f"unknown policy setting {k!r}")
                setattr(self, k, float(v))
        self.reset()

    def set_preset(self, name):
        if name not in self.scorer.presets:
            raise ValueError(f"preset must be one of {sorted(self.scorer.presets)}, got {name!r}")
        p = self.scorer.presets[name][self.kind]
        self.preset = name
        self.price, self.threshold = float(p["send"][0]), float(p["send"][1])
        c = p["commit"]
        self.rule = c[0]
        if self.rule == "risk":
            self.eps, self.ramp = float(c[1]), float(c[2])
        else:
            self.reply_price, self.reply_threshold = float(c[1]), float(c[2])

    @property
    def sent(self):
        return self._sent

    @property
    def silence_s(self):
        return self._sil * FRAME_S

    def reset(self):
        self._sil = 0
        self._wait = 1.0                  # chance of still not having sent, accumulated over the pause
        self._wd = 0.0                    # chance the considerate time has passed (from the `when` output), accumulated
        self._rep = 1.0                   # chance of still not being allowed to reply (considerate rule)
        self._sent = self._committed = False
        self.was_committed = False
        self.risk = 1.0

    def resume(self, silent_frames):
        """words arrived after a send although the speaking-now output stayed quiet: reopen the decision with this much silence behind it"""
        self.was_committed = self._committed
        self._sent = self._committed = False; self._sil = max(int(silent_frames), 0); self._wait = 1.0; self._rep = 1.0; self._wd = 0.0

    def retract(self):
        """take back a send that had no words to carry; the silence keeps counting"""
        self._sent = self._committed = False

    def _frame(self, sig, quiet, wd, wait, rep):
        """one frame of silence from the accumulated state -> (chance of having sent by now, reply allowed, risk, and the updated wait, rep, wd)"""
        if quiet < self.scorer.floor_quiet or sig is None:
            return 0.0, False, 1.0, wait, rep, wd
        h = float(sig[SIGNALS.index("when")])
        wd = 1.0 - (1.0 - wd) * (1.0 - min(max(h, 0.0), 1.0))
        x = self.scorer.features(sig, quiet, wd)
        pi = self.scorer.hand_off(self.preset, self.kind, x, self.price)
        wait = wait * (1.0 - pi)
        if self.rule == "risk":
            risk = self.scorer.risk(x)
            ok = risk <= min(self.eps + self.ramp * quiet * FRAME_S, 1.0)
        else:
            rep = rep * (1.0 - self.scorer.considerate_chance(x, self.reply_price))
            risk = rep
            ok = 1.0 - rep >= self.reply_threshold
        return 1.0 - wait, ok, risk, wait, rep, wd

    def would_send(self, sig):
        """would the next silent frame send if the recognizer were ready? (lets the caller probe it only when it matters)"""
        if self._sent:
            return False
        s = self._sil + 1
        if s >= CAP_FRAMES:
            return True
        done, ok, _, *_ = self._frame(sig, s, self._wd, self._wait, self._rep)
        return ok or done >= self.threshold

    def step(self, sig, speaking, asr_ready):
        """sig: the SIGNALS of this frame (None before the first); speaking: the user is voiced (speaking-now output at or above the scorer's
        theta, or the voice detector, as the caller decides); asr_ready: the recognizer has released the words"""
        if speaking:
            cancel = self._sent
            self.was_committed = self._committed
            self._sil = 0; self._wait = 1.0; self._rep = 1.0; self._wd = 0.0; self.risk = 1.0
            self._sent = self._committed = False
            return Decision("cancel" if cancel else "none", 0.0, "user resumed" if cancel else "")
        self._sil += 1
        s = self._sil * FRAME_S
        capped = self._sil >= CAP_FRAMES
        if self._committed:
            return Decision("none", s)
        done, ok, self.risk, self._wait, self._rep, self._wd = self._frame(sig, self._sil, self._wd, self._wait, self._rep)
        ok = capped or ok
        if self._sent:
            if ok:
                self._committed = True
                return Decision("commit", s, "cap" if capped else "reply")
            return Decision("none", s)
        if not asr_ready or not (capped or ok or done >= self.threshold):         # a reply that fires first sends with it
            return Decision("none", s)
        self._sent = True; self._committed = ok
        return Decision("send", s, "cap" if capped else "send", ok)


class ThresholdPolicy:
    """Hold or complete from one number: the decision branch's end-of-turn probability (`br_eot`, the output scored on TurnBench).

    The turn is complete at the first silent frame where that probability reaches `eot_threshold`, once the recognizer has released the
    words; send and commit happen together. Same silence floor and 3 s cap as `SendPolicy`, and the same interface, so the stream treats
    both alike. `risk` is 1 - the end-of-turn probability once the floor is reached, 1 before."""
    preset = "threshold"

    def __init__(self, scorer, eot_threshold=EOT_THRESHOLD, cap_s=3.0):
        eot_threshold = float(eot_threshold)
        if not 0.0 < eot_threshold < 1.0:
            raise ValueError(f"eot_threshold must be between 0 and 1, got {eot_threshold}")
        self.scorer = scorer
        self.eot_threshold = eot_threshold
        self.cap_s = float(cap_s)
        self.reset()

    def set_preset(self, name):
        raise ValueError("a threshold stream has no presets: change `eot_threshold` instead, or open the stream with policy='adaptive'")

    @property
    def sent(self):
        return self._sent

    @property
    def silence_s(self):
        return self._sil * FRAME_S

    def reset(self):
        self._sil = 0
        self._sent = False
        self.was_committed = False
        self.risk = 1.0

    def resume(self, silent_frames):
        """words arrived after a send although the speaking-now output stayed quiet: reopen the decision with this much silence behind it"""
        self.was_committed = self._sent
        self._sent = False; self._sil = max(int(silent_frames), 0)

    def retract(self):
        """take back a send that had no words to carry; the silence keeps counting"""
        self._sent = False

    def _complete(self, sig, quiet):
        if quiet >= CAP_FRAMES:
            return True, "cap"
        if sig is None or quiet < self.scorer.floor_quiet:
            return False, ""
        return float(sig[BR_EOT]) >= self.eot_threshold, "send"

    def would_send(self, sig):
        """would the next silent frame send if the recognizer were ready? (lets the caller probe it only when it matters)"""
        return not self._sent and self._complete(sig, self._sil + 1)[0]

    def step(self, sig, speaking, asr_ready):
        """as `SendPolicy.step`; a send is always committed at once"""
        if speaking:
            cancel = self._sent
            self.was_committed = self._sent
            self._sil = 0; self._sent = False; self.risk = 1.0
            return Decision("cancel" if cancel else "none", 0.0, "user resumed" if cancel else "")
        self._sil += 1
        s = self._sil * FRAME_S
        if sig is not None and self._sil >= self.scorer.floor_quiet:
            self.risk = 1.0 - float(sig[BR_EOT])
        if self._sent:
            return Decision("none", s)
        done, reason = self._complete(sig, self._sil)
        if not (done and asr_ready):
            return Decision("none", s)
        self._sent = True
        return Decision("send", s, reason, True)
