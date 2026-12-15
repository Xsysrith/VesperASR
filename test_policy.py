"""Send policy tests: the rules that never change (floor, cap, cancel, presets) on the release's own bundle. Needs models/vespersend.pt."""
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).parent
BUNDLE = next(iter((HERE / "models").rglob("vespersend.pt")), None)
needs_bundle = pytest.mark.skipif(BUNDLE is None, reason="models/vespersend.pt not downloaded")


def policy(preset="balanced", **kw):
    from vesper_send_policy import SendPolicy, SendScorer
    sc = SendScorer(torch.load(BUNDLE, map_location="cpu", weights_only=True))
    return SendPolicy(sc, preset, **kw)


def sig(done=0.9, now=0.0, when=0.1):
    """a frame of signals: the user reads as finished (done) and not speaking (now)"""
    from vesper_send_policy import SIGNALS
    s = np.full(len(SIGNALS), 0.5, np.float32)
    quiet = 1.0 / (1.0 + np.exp(0.27))         # user_12, user_20 at their neutral value: end_of_turn_probability is then br_eot itself
    for name, v in dict(br_eot=done, x_done=done, when=when, now=now, risk=1 - done, user_12=1 - quiet, user_20=1 - quiet).items():
        s[SIGNALS.index(name)] = v
    return s


@needs_bundle
def test_presets():
    p = policy("balanced")
    assert p.preset == "balanced"
    for name in ("instant", "snappy", "balanced", "careful", "patient"):
        p.set_preset(name); assert p.preset == name
    with pytest.raises(ValueError):
        p.set_preset("hasty")


@needs_bundle
def test_nothing_fires_while_speaking_or_before_the_floor():
    p = policy("instant")
    for _ in range(50):
        assert p.step(sig(now=0.95), True, True).action == "none"
    for i in range(7):                                    # fewer silent frames than the scorer's floor
        assert p.step(sig(), False, True).action == "none"


@needs_bundle
def test_the_cap_always_fires_after_3_s_of_silence():
    p = policy("patient")
    got = None
    for i in range(160):
        d = p.step(sig(done=0.01, when=0.0), False, True)
        if d.action == "send":
            got = i + 1; break
    assert got is not None and got <= 150


@needs_bundle
def test_a_send_is_cancelled_when_the_user_resumes():
    p = policy("instant")
    d = None
    for i in range(150):
        d = p.step(sig(done=0.99, when=1.0), False, True)
        if d.action == "send":
            break
    assert d.action == "send" and p.sent
    assert p.step(sig(now=0.95), True, True).action == "cancel" and not p.sent


@needs_bundle
def test_a_send_waits_for_the_recognizer():
    p = policy("instant")
    for i in range(60):
        assert p.step(sig(done=0.99, when=1.0), False, False).action == "none"
    assert p.step(sig(done=0.99, when=1.0), False, True).action in ("send", "none")


def threshold_policy(p=0.5):
    from vesper_send_policy import SendScorer, ThresholdPolicy
    return ThresholdPolicy(SendScorer(torch.load(BUNDLE, map_location="cpu", weights_only=True)), p)


@needs_bundle
def test_threshold_completes_at_the_floor_when_the_probability_is_reached():
    p = threshold_policy(0.5)
    floor = p.scorer.floor_quiet
    for _ in range(floor - 1):
        assert p.step(sig(done=0.9), False, True).action == "none"           # below the floor nothing fires, however sure
    d = p.step(sig(done=0.9), False, True)
    assert (d.action, d.commit, d.reason) == ("send", True, "send") and p.sent
    assert p.step(sig(done=0.9), False, True).action == "none"               # one send per pause
    assert p.risk == pytest.approx(0.1)


@needs_bundle
def test_threshold_holds_below_the_probability_until_the_cap():
    from vesper_send_policy import CAP_FRAMES
    p = threshold_policy(0.5)
    acts = [p.step(sig(done=0.49), False, True) for _ in range(CAP_FRAMES)]
    assert [d.action for d in acts[:-1]] == ["none"] * (CAP_FRAMES - 1)
    assert (acts[-1].action, acts[-1].commit, acts[-1].reason) == ("send", True, "cap")


@needs_bundle
def test_threshold_waits_for_the_recognizer_and_cancels_on_speech():
    p = threshold_policy(0.5)
    for _ in range(20):
        assert p.step(sig(done=0.9), False, False).action == "none"
    assert p.would_send(sig(done=0.9))
    assert p.step(sig(done=0.9), False, True).action == "send"
    d = p.step(sig(done=0.9, now=0.9), True, True)
    assert d.action == "cancel" and p.was_committed and not p.sent


@needs_bundle
def test_threshold_settings_are_checked():
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError):
            threshold_policy(bad)
    with pytest.raises(ValueError):
        threshold_policy().set_preset("patient")
