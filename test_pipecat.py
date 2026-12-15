"""Tests for the Pipecat integration: the frames each runtime event sequence becomes (a scripted stream stands in for the model),
and one run through a real Pipecat pipeline. Skipped when pipecat-ai is not installed.

    pytest -q test_pipecat.py
"""
import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    BotStartedSpeakingFrame,
    EagerTranscriptionFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    TranscriptionFrame,
    UserTurnResponseCancelFrame,
)
from pipecat.tests.utils import run_test  # noqa: E402

from vesperasr import Cancel, Commit, Interrupt, Send, Transcript, Word  # noqa: E402
from vesperasr_pipecat import VesperASRSTTService  # noqa: E402


class ScriptedStream:
    """stands in for VesperASR's Stream: push() returns the next scripted batch of events, finish() the last one"""

    def __init__(self, batches=(), final=()):
        self.batches, self.final, self.tts_playing, self.pushed = list(batches), list(final), False, 0

    def push(self, audio):
        self.pushed += len(audio)
        return self.batches.pop(0) if self.batches else []

    def finish(self):
        return self.final


class ScriptedRuntime:
    def __init__(self, stream=None):
        self.s = stream or ScriptedStream()

    def stream(self, **kw):
        return self.s


def words(*spec):
    return [Word(text, start, end, start) for text, start, end in spec]


def turn(t, ws, act="turn", commit=True):
    """a send with its transcript (and the commit, on the same frame unless commit=False)"""
    ev = [Send(t, act={"turn": 0.1, "backchannel": 0.1, "floor_take": 0.1, "no_floor_take": 0.1} | {act: 0.9}),
          Transcript(t, t, " ".join(w.text for w in ws), None, [], ws)]
    return ev + [Commit(t)] if commit else ev


def service(**kw):
    """a service that records what it pushes and broadcasts instead of sending it down a pipeline"""
    s = VesperASRSTTService(ScriptedRuntime(), **kw)
    s.out = []

    async def push_frame(frame, direction=None):
        s.out.append(frame)

    async def broadcast_frame(cls, **_):
        s.out.append(cls)
    s.push_frame, s.broadcast_frame = push_frame, broadcast_frame
    return s


def kinds(s):
    names = {ProposedUserStartedSpeakingFrame: "start", ProposedUserStoppedSpeakingFrame: "stop"}
    out = []
    for f in s.out:
        if isinstance(f, type):
            out.append(names[f])
        elif isinstance(f, EagerTranscriptionFrame):
            out.append(f"eager:{f.text}")
        elif isinstance(f, InterimTranscriptionFrame):
            out.append(f"interim:{f.text}")
        elif isinstance(f, TranscriptionFrame):
            out.append(f"final:{f.text}")
        elif isinstance(f, UserTurnResponseCancelFrame):
            out.append("withdraw")
    return out


def run(s, *batches):
    async def go():
        for b in batches:
            await s._handle(b)
    asyncio.run(go())


def test_turn_opens_on_the_first_word_and_ends_on_the_commit():
    s = service(enable_eager_end_of_turn=True)
    w = words(("hello", 0.1, 0.4), ("there", 0.5, 0.8))
    run(s, w[:1], w[1:], turn(1.2, w))
    assert kinds(s) == ["start", "interim:hello", "interim:hello there", "final:hello there", "stop"]   # committed on the send's frame: no eager
    final = [f for f in s.out if type(f) is TranscriptionFrame][0]
    assert isinstance(final.result, Transcript) and final.finalized


def test_eager_send_then_withdraw_then_final():
    s = service(enable_eager_end_of_turn=True)
    a, b = words(("so", 0.1, 0.3)), words(("then", 1.5, 1.8))
    run(s, a, turn(0.8, a, commit=False), [Cancel(1.4, committed=False)], b, turn(2.2, a + b, commit=False), [Commit(2.4)])
    assert kinds(s) == ["start", "interim:so", "eager:so", "withdraw", "interim:so then", "eager:so then", "final:so then", "stop"]


def test_no_eager_frames_unless_enabled():
    s = service()
    a = words(("so", 0.1, 0.3))
    run(s, a, turn(0.8, a, commit=False), [Cancel(1.4, committed=False)], turn(2.2, a, commit=False), [Commit(2.4)])
    assert kinds(s) == ["start", "interim:so", "final:so", "stop"]


def test_backchannel_over_the_bot_is_dropped_and_never_comes_back():
    s = service()
    s._bot_speaking = True
    bc, more = words(("mm-hm", 0.2, 0.5)), words(("wait", 1.4, 1.6))
    run(s, bc, turn(0.9, bc, act="backchannel"))
    assert kinds(s) == []
    s._bot_speaking = False
    run(s, [Cancel(1.4, committed=True)], more, turn(2.0, bc + more))          # the runtime merges it into the next turn's transcript
    assert kinds(s) == ["start", "interim:wait", "final:wait", "stop"]


def test_a_turn_that_ends_over_the_bot_and_is_not_a_backchannel_interrupts():
    s = service()
    s._bot_speaking = True
    w = words(("stop", 0.2, 0.5))
    run(s, w, turn(0.9, w, act="floor_take"))
    assert kinds(s) == ["start", "final:stop", "stop"]


def test_interrupt_opens_the_turn_over_the_bot():
    s = service()
    s._bot_speaking = True
    run(s, words(("no", 0.2, 0.4)), [Interrupt(0.5)], words(("wait", 0.6, 0.9)))
    assert kinds(s) == ["start", "interim:no wait"]


def test_going_on_after_a_commit_is_a_new_turn_without_the_old_words():
    s = service()
    a, b = words(("one", 0.1, 0.4)), words(("two", 1.6, 1.9))
    run(s, a, turn(0.8, a), [Cancel(1.5, committed=True)], b, turn(2.4, a + b))
    assert kinds(s) == ["start", "interim:one", "final:one", "stop", "start", "interim:two", "final:two", "stop"]


def test_going_on_after_a_commit_while_the_bot_speaks_waits_for_an_interrupt():
    s = service()
    a = words(("one", 0.1, 0.4))
    run(s, a, turn(0.8, a))
    s._bot_speaking = True
    run(s, [Cancel(1.5, committed=True)])
    assert kinds(s)[-1] == "stop"


def test_bad_settings_fail_at_construction():
    from vesperasr import VesperASR
    models = Path(__file__).resolve().parent / "models"
    if not (models / "vesperturn_int8.pt").exists():
        pytest.skip("release files not downloaded into ./models")
    rt = VesperASR(models)
    with pytest.raises(ValueError):
        VesperASRSTTService(rt, policy="threshold", preset="snappy")
    with pytest.raises(ValueError):
        VesperASRSTTService(rt, policy="threshold", eot_threshold=1.5)
    VesperASRSTTService(rt, policy="threshold", eot_threshold=0.6)


def test_pipeline_pushes_all_audio_in_order_and_ends_the_turn_at_the_end_of_the_call():
    w = words(("bye", 0.1, 0.4))
    stream = ScriptedStream(batches=[w], final=turn(0.9, w))
    svc = VesperASRSTTService(ScriptedRuntime(stream))
    pcm = np.zeros(320, np.int16).tobytes()                                       # 20 ms frames at 16 kHz
    frames = [BotStartedSpeakingFrame()] + [InputAudioRawFrame(pcm, 16000, 1) for _ in range(50)]
    down, _ = asyncio.run(run_test(svc, frames_to_send=frames))
    assert stream.pushed == 50 * 320                                              # every sample reached the runtime
    assert stream.tts_playing                                                     # the bot's state reached the stream
    assert [f.text for f in down if type(f) is TranscriptionFrame] == ["bye"]


class FailingStream(ScriptedStream):
    def push(self, audio):
        raise RuntimeError("CUDA error: out of memory")


def test_a_runtime_failure_is_reported_cancels_the_pipeline_and_audio_stops_queueing():
    from pipecat.frames.frames import CancelWorkerFrame, ErrorFrame
    svc = VesperASRSTTService(ScriptedRuntime(FailingStream()))
    pcm = np.zeros(320, np.int16).tobytes()
    _, up = asyncio.run(run_test(svc, frames_to_send=[InputAudioRawFrame(pcm, 16000, 1) for _ in range(20)]))
    errors = [f for f in up if isinstance(f, ErrorFrame)]
    assert errors and "out of memory" in errors[0].error
    assert any(isinstance(f, CancelWorkerFrame) for f in up)
    assert len(svc._audio) == 0


def test_an_odd_trailing_byte_waits_for_its_pair():
    s = service()
    s._audio += b"\x01\x00\x02"
    assert s._take_audio().tolist() == [1] and bytes(s._audio) == b"\x02"
