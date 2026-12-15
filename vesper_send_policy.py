"""When to give the user's words to the LLM, and when to start talking.

A pause is counted while both the turn model and the voice detector read quiet. Each pause is decided in two stages:

  send     hand the words to the LLM. A send costs nothing the user can hear, so it should be early. At the first moment a send is possible a
           small model (`send_now` in the policy file) judges how likely the user is to go on: at or below the preset's level the words go at
           once. Otherwise the sentence sounds unfinished and waits for the send network, which weighs the model's outputs, the silence so
           far, how close the commit is and your app's start-up time (`report_startup`). Stricter presets leave more time before the reply,
           so they hold more back. `send_now=0` turns the early look off.
  commit   start talking. A network gives a per-frame chance that now is a good time to answer, graded by how long people wait; the commit
           fires once the chance accumulated over the pause reaches the preset's threshold. A backstop beside it, an estimator of the chance
           that the user goes on, shortens the slow tail: the commit also fires once that estimate drops to the preset's level.

Nothing happens before the policy file's `floor_quiet` frames of silence (0.16 s), and both stages happen at 3 s at the latest. A commit that
is due before the send also sends. If the user speaks again after a send, it is cancelled. The presets (instant, snappy, balanced, careful,
patient) were fitted on held-out conversations.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

FRAME_S = 0.02
CAP_FRAMES = 150                  # 3 s of silence: whatever is pending goes out
MISS_FRAMES = 75                  # the outcome output was taught on the first 1.5 s of a pause only
STARTUP_RANGE = (0.1, 2.5)        # seconds from send to first reply audio the send networks were fitted for
STARTUP_SMOOTHING = 0.2           # weight of the newest report
SIGNALS = ("br_eot", "eot_why", "x_finished", "x_done", "risk_new", "risk_new1", "go_patient", "go_quick", "when", "now", "risk",
           "mix_eot", "mix_int", "left_none", "left_two", "next_user", "next_user_floor", "next_other", "cur_backchannel", "cur_floor",
           "noise", "word_02", "word_04", "word_10", "word_30", "word2_10", "user_02", "user_06", "user_12", "user_20", "other_06", "other_20",
           "floor_user", "floor_user_late", "floor_other", "complete", "cut_off")
BR_EOT = SIGNALS.index("br_eot")
USER_12, USER_20 = SIGNALS.index("user_12"), SIGNALS.index("user_20")
FAR_WEIGHT, FAR_MEAN = 0.78, -0.27    # end_of_turn_probability's two constants, fitted on held-out sessions
EOT_THRESHOLD = 0.5                   # ThresholdPolicy default: the threshold declared for TurnBench (0.501); held-out conversations pick the same


def end_of_turn_probability(br_eot, user_12, user_20):
    """the end-of-turn probability the runtime reports and threshold mode reads: the end-of-turn output, moved up when the model expects the user to
    stay quiet 0.6 to 2 s from now (user_12, user_20) and down when it expects more speech. Numbers or arrays"""
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    quiet = 1.0 - 0.5 * (np.asarray(user_12, np.float64) + np.asarray(user_20, np.float64))
    return 1.0 / (1.0 + np.exp(-(logit(np.asarray(br_eot, np.float64)) + FAR_WEIGHT * (logit(quiet) - FAR_MEAN))))


def _eot(sig):
    return float(end_of_turn_probability(sig[BR_EOT], sig[USER_12], sig[USER_20]))


@dataclass
class Decision:
    action: str = "none"          # "none" | "send" | "commit" | "cancel"
    silence_s: float = 0.0
    reason: str = ""
    commit: bool = False          # on "send": the commit condition already holds at this frame


def _stack(states):
    """the seeds of one three-layer network as stacked weights, so all of them run in one pass"""
    return [(torch.stack([s[f"{i}.weight"] for s in states]), torch.stack([s[f"{i}.bias"] for s in states])[:, None, :]) for i in (0, 2, 4)]


def _run(net, x):
    """x (1, 1, inputs) -> logits (seeds, 1, outputs)"""
    hidden = x.expand(net[0][0].shape[0], -1, -1)
    for i, (weight, bias) in enumerate(net):
        hidden = torch.matmul(hidden, weight.transpose(1, 2)) + bias
        if i < len(net) - 1:
            hidden = F.gelu(hidden)
    return hidden


def _logit(p, floor=1e-4):
    p = np.clip(p, floor, 1 - floor)
    return np.log(p / (1 - p))


class SendScorer:
    """the models of one policy file (vespersend.pt): commit networks shared by all presets, and each preset's send networks"""
    def __init__(self, bundle):
        self.names = tuple(bundle["names"])                        # the inputs of the commit and send networks
        self.theta = float(bundle["theta"])                        # speaking-now output at or above this means the user is talking
        self.floor_quiet = int(bundle["floor_quiet"])              # silent frames before anything may happen
        self.presets = {name: dict(v) for name, v in bundle["presets"].items()}
        self.meta = dict(bundle.get("meta", {}))
        if tuple(bundle.get("send_inputs", ())) != ("commit", "startup"):           # what the send networks read beside the commit network's inputs
            raise ValueError("the policy file does not match this code: download it again with get_models.py")
        self.startup_s = float(bundle.get("startup_s", 0.7))
        self.considerate = _stack(bundle["considerate"])
        self.hand = {name: _stack(v["considerate"]["send_nets"]) for name, v in self.presets.items()}
        self.outcome = self.names.index("br_eot")
        early = bundle.get("send_now")                             # optional: {mean, std, weight, bias, levels per preset}
        self.send_now = None
        self.send_now_levels = {}
        if early is not None:
            vector = lambda key: np.asarray(early[key], np.float64)
            self.send_now = (vector("mean"), vector("std"), vector("weight"), float(early["bias"]))
            if any(v.shape != (len(SIGNALS),) for v in self.send_now[:3]):
                raise ValueError("the policy file's send_now model does not match this code's signals")
            self.send_now_levels = {name: float(v) for name, v in early["levels"].items()}
        backstop = bundle.get("backstop")                          # optional: {nets, share}
        self.backstop = _stack(backstop["nets"]) if backstop else None
        self.backstop_share = float(backstop["share"]) if backstop else 0.0
        self.index = [SIGNALS.index(n) if n in SIGNALS else None for n in self.names]      # where each input sits; None = computed here

    def features(self, sig, quiet, when_done):
        """the network inputs for one silent frame. sig: its (len(SIGNALS),) numbers; quiet: silent frames so far;
        when_done: the accumulated chance that the considerate time has passed"""
        seconds = quiet * FRAME_S
        columns = [seconds / 1.5 - 1.0, float(np.log(seconds + 0.05))]
        for name, i in zip(self.names, self.index):
            value = when_done if i is None else float(sig[i])
            missing = name == "br_eot" and quiet >= MISS_FRAMES      # the output was not taught this far into a pause
            columns.append(float(_logit(0.5 if missing else value)) / 3.0)
            if name == "br_eot":
                columns.append(1.0 if missing else 0.0)
        return torch.tensor([[columns]], dtype=torch.float32)

    def unfinished(self, sig):
        """the `send_now` model's chance that the user is about to go on"""
        mean, std, weight, bias = self.send_now
        z = (_logit(np.asarray(sig, np.float64)) - mean) / std
        return float(1.0 / (1.0 + np.exp(-(z @ weight + bias))))

    @torch.no_grad()
    def go_on(self, sig, quiet):
        """the backstop's estimate after `quiet` silent frames: P(the user goes on), blended with P(a considerate listener still waits)"""
        seconds = np.float32(quiet * FRAME_S)
        inputs = np.concatenate([_logit(np.asarray(sig, np.float32)) / 4.0, [seconds / 1.5 - 1.0, np.log(seconds + 0.05)]]).astype(np.float32)
        out = torch.sigmoid(_run(self.backstop, torch.from_numpy(inputs)[None, None]))[:, 0].mean(0)
        return float((1.0 - self.backstop_share) * out[0] + self.backstop_share * out[-1])

    @torch.no_grad()
    def hand_off(self, preset, x, price, progress=0.0, startup_s=0.7):
        """per-frame chance of sending. progress: how close the commit is, 0..1"""
        extra = torch.tensor([[[float(_logit(progress)) / 3.0, float(np.log(price / 0.5)), float(np.log(startup_s / 0.7))]]], dtype=torch.float32)
        return float(torch.sigmoid(_run(self.hand[preset], torch.cat([x, extra], -1))[..., 0] - 3.0).mean())

    @torch.no_grad()
    def considerate_chance(self, x, price):
        price_input = torch.full((1, 1, 1), float(np.log(price / 0.5)))
        return float(torch.sigmoid(_run(self.considerate, torch.cat([x, price_input], -1))[..., 0] - 3.0).mean())


class SendPolicy:
    """one decision per silence. Call `step` once per 20 ms frame"""
    cap_s = CAP_FRAMES * FRAME_S

    def __init__(self, scorer, preset="balanced", **overrides):
        self.scorer = scorer
        self.startup_s = scorer.startup_s
        self.set_preset(preset)
        for k, v in overrides.items():
            if v is not None:
                if k not in ("price", "threshold", "reply_price", "reply_threshold", "send_now"):
                    raise TypeError(f"unknown policy setting {k!r}")
                if not np.isfinite(float(v)):
                    raise ValueError(f"policy setting {k!r} must be a finite number, got {v!r}")
                setattr(self, k, float(v))
        self.reset()

    def set_preset(self, name):
        if name not in self.scorer.presets:
            raise ValueError(f"preset must be one of {sorted(self.scorer.presets)}, got {name!r}")
        p = self.scorer.presets[name]["considerate"]
        self.preset = name
        self.send_now = self.scorer.send_now_levels.get(name, 0.0)
        self.price, self.threshold = float(p["send"][0]), float(p["send"][1])
        self.backstop_level = tuple(float(v) for v in p["backstop"]) if p.get("backstop") else None
        self.reply_price, self.reply_threshold = float(p["commit"][1]), float(p["commit"][2])

    def report_startup(self, seconds):
        """the time one reply took from its send to its first audio; the send timing follows the running average"""
        seconds = float(seconds)
        if not np.isfinite(seconds) or seconds <= 0:
            return
        seconds = min(max(seconds, STARTUP_RANGE[0]), STARTUP_RANGE[1])
        self.startup_s += STARTUP_SMOOTHING * (seconds - self.startup_s)

    @property
    def sent(self):
        return self._sent

    @property
    def silence_s(self):
        return self._sil * FRAME_S

    def reset(self):
        self._sil = 0
        self._asked = False               # the one `send_now` look of this pause has happened
        self._wait = 1.0                  # chance of still not having sent, accumulated over the pause
        self._wd = 0.0                    # chance the considerate time has passed (from the `when` output), accumulated
        self._rep = 1.0                   # chance of still not being allowed to reply (considerate rule)
        self._sent = self._committed = False
        self.was_committed = False
        self.risk = 1.0

    def resume(self, silent_frames):
        """words arrived after a send although the speaking-now output stayed quiet: reopen the decision with this much silence behind it"""
        self.was_committed = self._committed
        self._sent = self._committed = False; self._sil = max(int(silent_frames), 0); self._asked = False; self._wait = 1.0; self._rep = 1.0; self._wd = 0.0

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
        rep = rep * (1.0 - self.scorer.considerate_chance(x, self.reply_price))
        ok = 1.0 - rep >= self.reply_threshold
        pi = self.scorer.hand_off(self.preset, x, self.price, 1.0 - rep, self.startup_s)      # after the commit: it is an input
        wait = wait * (1.0 - pi)
        if not ok and self.backstop_level is not None and self.scorer.backstop is not None:
            eps, ramp = self.backstop_level
            ok = self.scorer.go_on(sig, quiet) <= min(eps + ramp * quiet * FRAME_S, 1.0)
        return 1.0 - wait, ok, rep, wait, rep, wd

    def _at_once(self, sig, quiet):
        """is this the pause's first chance to send, and does the sentence sound finished enough to take it?"""
        if self._asked or sig is None or quiet < self.scorer.floor_quiet or self.scorer.send_now is None or self.send_now <= 0:
            return False
        return self.scorer.unfinished(sig) <= self.send_now

    def would_send(self, sig):
        """would the next silent frame send if the recognizer were ready? (lets the caller probe it only when it matters)"""
        if self._sent:
            return False
        s = self._sil + 1
        if s >= CAP_FRAMES or self._at_once(sig, s):
            return True
        done, ok, _, *_ = self._frame(sig, s, self._wd, self._wait, self._rep)
        return ok or done >= self.threshold

    def step(self, sig, speaking, asr_ready):
        """sig: the SIGNALS of this frame (None before the first); speaking: the user is voiced (speaking-now output at or above the scorer's
        theta, or the voice detector, as the caller decides); asr_ready: the recognizer has released the words"""
        if speaking:
            cancel = self._sent
            self.was_committed = self._committed
            self._sil = 0; self._asked = False; self._wait = 1.0; self._rep = 1.0; self._wd = 0.0; self.risk = 1.0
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
        now = asr_ready and self._at_once(sig, self._sil)
        if asr_ready and sig is not None and self._sil >= self.scorer.floor_quiet:
            self._asked = True
        if not asr_ready or not (capped or ok or now or done >= self.threshold):  # a reply that fires first sends with it
            return Decision("none", s)
        self._sent = True; self._committed = ok
        return Decision("send", s, "cap" if capped else "send", ok)


class ThresholdPolicy:
    """Hold or complete from one number: the end-of-turn probability (`end_of_turn_probability`, the number scored on TurnBench).

    The turn is complete at the first silent frame where that probability reaches `eot_threshold`, once the recognizer has released the
    words; send and commit happen together. Same silence floor and 3 s cap as `SendPolicy`, and the same interface, so the stream treats
    both alike. `risk` is 1 - the end-of-turn probability once the floor is reached, 1 before."""
    preset = "threshold"
    cap_s = CAP_FRAMES * FRAME_S

    def __init__(self, scorer, eot_threshold=EOT_THRESHOLD):
        eot_threshold = float(eot_threshold)
        if not 0.0 < eot_threshold < 1.0:
            raise ValueError(f"eot_threshold must be between 0 and 1, got {eot_threshold}")
        self.scorer = scorer
        self.eot_threshold = eot_threshold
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
        return _eot(sig) >= self.eot_threshold, "send"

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
            self.risk = 1.0 - _eot(sig)
        if self._sent:
            return Decision("none", s)
        done, reason = self._complete(sig, self._sil)
        if not (done and asr_ready):
            return Decision("none", s)
        self._sent = True
        return Decision("send", s, reason, True)
