"""Smoke tests for the runtime. The policy tests need nothing; the stream tests need the release files in ./models (skipped otherwise).

    pytest -q test_policy.py test_runtime.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MODELS = HERE / "models"
needs_models = pytest.mark.skipif(not (MODELS / "vesperturn_int8.pt").exists(), reason="release files not downloaded into ./models")


def test_vocalization_package_loads():
    from vesper_vocalization import VocalizationReader
    p = MODELS / "vespervocalization_int8.pt"
    if not p.exists():
        pytest.skip("vespervocalization_int8.pt not present")
    assert VocalizationReader.from_package(p) is not None


@needs_models
def test_stream_events_and_end_of_stream_send():
    import vesperasr as V
    s = V.VesperASR(MODELS).stream("balanced")
    rng = np.random.default_rng(0)
    audio = (0.01 * rng.standard_normal(16000 * 3)).astype(np.float32)           # noise: no speech, so no turn to send
    ev = []
    for k in range(0, len(audio), 4480):
        ev += s.push(audio[k:k + 4480])
    ev += s.finish()
    assert not [e for e in ev if isinstance(e, (V.Send, V.Transcript))]
    assert len(s.risk) == len(s.hazards) > 100 and all(0.0 <= r <= 1.0 for r in s.risk)
    h = np.stack(list(s.hazards[:len(s.hazards)]))                               # [end of turn, 0, barge-in, take-over]
    assert h.shape[1] == 4 and (h >= 0).all() and (h <= 1).all() and not h[:, 1].any() and h[:, 3].any()


@needs_models
def test_preset_is_a_runtime_setting():
    import vesperasr as V
    rt = V.VesperASR(MODELS)
    s = rt.stream("balanced")
    s.policy.set_preset("patient")
    assert s.policy.preset == "patient" and s.policy.threshold == rt.scorer.presets["patient"]["considerate"]["send"][1]
    assert rt.stream("balanced", threshold=0.3).policy.threshold == 0.3 and rt.stream().policy.preset == "balanced"
    with pytest.raises(ValueError):
        s.policy.set_preset("hasty")


def _duck_run(frames, interrupt_at=None):
    """drive Stream._duck_step on a stub: frames = (user_voiced, agent_speaking) per 20 ms; returns the event names in order"""
    import types
    import vesperasr as V
    s = types.SimpleNamespace(duck=True, _duck_n=3, _duck_rel=20, ducked=False, _duck_block=False, _quiet=0, voiced=0)
    out = []
    for i, (voiced, speaking) in enumerate(frames):
        s.voiced = s.voiced + 1 if voiced else 0
        for e in V.Stream._duck_step(s, i * 0.02, speaking, i == interrupt_at):
            out.append(type(e).__name__)
    return out


def test_duck_then_restore_when_the_user_does_not_interrupt():
    on, off = (True, True), (False, True)
    assert _duck_run([off] * 5 + [on] * 5 + [off] * 30) == ["Duck", "Unduck"]


def test_duck_then_interrupt_has_no_unduck_and_no_second_duck():
    on = (True, True)
    assert _duck_run([on] * 10 + [on] * 30, interrupt_at=12) == ["Duck"]


def test_no_duck_when_agent_is_silent_or_blip_is_shorter_than_gate():
    assert _duck_run([(True, False)] * 20) == []
    assert _duck_run([(True, True)] * 2 + [(False, True)] * 30) == []


def test_unduck_when_agent_stops_speaking_while_ducked():
    assert _duck_run([(True, True)] * 5 + [(True, False)] * 2) == ["Duck", "Unduck"]


@needs_models
def test_pause_reading_is_streamed_per_frame():
    import vesperasr as V
    s = V.VesperASR(MODELS).stream("balanced")
    rng = np.random.default_rng(1)
    audio = (0.05 * rng.standard_normal(16000 * 3)).astype(np.float32)
    for k in range(0, len(audio), 4480):
        s.push(audio[k:k + 4480])
    s.finish()
    assert len(s.why) == len(s.risk) > 100
    for w, r in zip(s.why, s.risk):
        assert 0.0 <= r <= 1.0 and (abs(float(w.sum()) - 1.0) < 1e-4 or float(w.sum()) == 0.0)      # a distribution; all zero in standby


@needs_models
def test_model_files_carry_the_runtime_version():
    import warnings
    import torch
    import vesperasr as V
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)                       # a mixed-release folder would warn
        V.VesperASR(MODELS)
    for f in ("vesperturn_int8.pt", "vespervocalization_int8.pt"):
        assert torch.load(MODELS / f, map_location="cpu", weights_only=True)["meta"]["version"] == V.MODELS_VERSION


@needs_models
def test_vocalization_can_be_left_out():
    import vesperasr as V
    full, bare = V.VesperASR(MODELS), V.VesperASR(MODELS, vocalization=False)
    a = _noise(0)
    x, y = full.transcribe(a), bare.transcribe(a)
    assert bare.voc is None
    assert [type(e).__name__ for e in x.events] == [type(e).__name__ for e in y.events] and x.text == y.text
    assert all(w.whisper == 0.0 for w in y.events if isinstance(w, V.Word))
    assert all(e.whisper is None and e.segments == [] for e in y.events if isinstance(e, V.Transcript))


@needs_models
def test_audio_shorter_than_the_encoder_chunk_finishes():
    import vesperasr as V
    rt = V.VesperASR(MODELS, device="cpu", warmup=False)
    rng = np.random.default_rng(0)
    for n in (1, 479, 1148, 1400, 1440, 5000):                  # from one sample up: nothing may reach the encoder in a size it rejects
        s = rt.stream("balanced")
        s.push((0.05 * rng.standard_normal(n)).astype(np.float32))
        s.finish()
    with pytest.raises(FileNotFoundError):
        rt.transcribe(str(MODELS / "no_such_file.wav"))


def test_missing_model_folder_gives_a_clear_error(tmp_path):
    import vesperasr as V
    with pytest.raises(FileNotFoundError, match="download the release files"):
        V.VesperASR(tmp_path)


# ---- robustness: input handling and concurrent streams ----
def _noise(seed, sec=4.0):
    rng = np.random.default_rng(seed); n = int(16000 * sec); t = np.arange(n) / 16000
    return (0.2 * np.sin(2 * np.pi * (150 + 40 * seed) * t) * (np.sin(2 * np.pi * 1.5 * t) > 0) + 0.01 * rng.standard_normal(n)).astype(np.float32)


@needs_models
def test_input_types_and_edge_blocks():
    import vesperasr as V
    rt = V.VesperASR(MODELS)
    a = _noise(0, 2.0)
    base = rt.stream("balanced"); base.push(a); base.finish()
    for conv in (lambda x: x.astype(np.float64), lambda x: x[:, None], lambda x: (x * 32768).astype(np.int16)):
        s = rt.stream("balanced"); s.push(conv(a)); s.finish()
        assert len(s.risk) == len(base.risk)
        assert np.allclose(s.risk, base.risk, atol=0.05)                       # int16 rounding only
    s = rt.stream("balanced")
    assert s.push(np.zeros(0, np.float32)) == []                               # empty block
    bad = a.copy(); bad[100] = np.nan; bad[200] = np.inf
    s.push(bad)                                                                # non-finite samples are silence, not a crash
    assert all(np.isfinite(s.risk)) and np.isfinite(np.asarray(list(s.why))).all()
    with pytest.raises(ValueError):
        s.push(np.zeros((100, 2), np.float32))                                 # stereo
    with pytest.raises(TypeError):
        s.push(np.zeros(100, np.int32))
    s.finish()
    assert s.finish() == []                                                    # finishing twice is harmless
    with pytest.raises(RuntimeError):
        s.push(a[:100])                                                        # push after finish


@needs_models
def test_finish_with_no_audio_and_tiny_blocks():
    import vesperasr as V
    rt = V.VesperASR(MODELS)
    assert rt.stream("snappy").finish() == []
    s = rt.stream("snappy")
    for k in range(0, 8000, 7):                                                # 7-sample blocks
        s.push(_noise(1, 0.6)[k:k + 7])
    s.finish()


@needs_models
def test_concurrent_streams_do_not_share_state():
    import vesperasr as V
    rt = V.VesperASR(MODELS); a, b = _noise(0), _noise(3)
    def solo(x):
        s = rt.stream("balanced")
        for k in range(0, len(x), 4480):
            s.push(x[k:k + 4480])
        return s
    sa, sb = solo(a), solo(b)
    ia, ib = rt.stream("balanced"), rt.stream("balanced")                      # interleaved on the same loaded model
    for k in range(0, len(a), 4480):
        ia.push(a[k:k + 4480]); ib.push(b[k:k + 4480])
    assert np.allclose(ia.risk, sa.risk, atol=1e-6) and np.allclose(ib.risk, sb.risk, atol=1e-6)
    assert np.allclose(np.asarray(list(ia.why)), np.asarray(list(sa.why)), atol=1e-6) and np.allclose(np.asarray(list(ib.why)), np.asarray(list(sb.why)), atol=1e-6)
    assert not np.allclose(ia.hazards, ib.hazards)                             # the two streams really were different


def _turn_inputs(torch, seed, n):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 255, (2, n, 80), generator=g).float(), torch.rand(n, 2, generator=g), torch.rand(n, 10, generator=g),
            torch.randn(n, 1026, generator=g))


def _turn_run(torch, net, inputs, sizes, dev):
    st, at, got = net.new_state(), 0, []
    for n in sizes:
        mel, vad, stf, nem = inputs
        o = net.step(mel[:, at:at + n].to(dev), vad[at:at + n].to(dev), stf[at:at + n].to(dev), nem[at:at + n].to(dev), st)
        got.append({k: o[k].cpu() for k in ("event", "floor", "resume", "now")}); at += n
    return {k: torch.cat([x[k] for x in got]) for k in got[0]}


@needs_models
def test_turn_head_outputs_do_not_depend_on_chunk_sizes():
    """the runtime feeds the turn head in chunks of any size; up to int8 activation rounding they must read the same"""
    import torch
    import vesperasr as V
    from vesper_turn import TurnNetwork
    torch.set_num_threads(1)
    b = torch.load(MODELS / "vesperturn_int8.pt", map_location="cpu", weights_only=True)
    net = TurnNetwork(b, "cpu", V.WIN)
    x = _turn_inputs(torch, 0, 140)
    a, c = _turn_run(torch, net, x, [140], "cpu"), _turn_run(torch, net, x, [1, 7, 28, 3, 28, 28, 5, 28, 12], "cpu")
    for k in a:
        assert float((a[k] - c[k]).abs().mean()) < 2e-3 and float((a[k] - c[k]).abs().max()) < 0.1, k


def test_hist_keeps_absolute_indices():
    from vesper_hist import Hist, Frames
    h = Hist(); h += list(range(10)); h.trim(6)
    assert len(h) == 10 and h[6] == 6 and h[-1] == 9 and h[7:10] == [7, 8, 9]
    with pytest.raises(IndexError):
        h[5]
    with pytest.raises(IndexError):
        h[0:3]
    assert Hist(strict=False).__class__ is Hist
    f = Frames(np.arange(10).reshape(5, 2), 3)
    assert len(f) == 8 and f[4].tolist() == [2, 3] and f[np.array([3, 7])].shape == (2, 2)
    with pytest.raises(IndexError):
        f[2]


@needs_models
def test_stream_memory_is_bounded_and_outputs_unchanged():
    import vesperasr as V
    rt = V.VesperASR(MODELS)
    x = _noise(1, 70.0)
    a = rt.stream(history_s=10.0); b = rt.stream(history_s=None)
    for k in range(0, len(x), 4480):
        a.push(x[k:k + 4480]); b.push(x[k:k + 4480])
    assert len(a.risk) == len(b.risk) and len(a.risk.a) <= 500 + 8 and len(b.risk.a) == len(b.risk)
    assert np.array_equal(np.asarray(a.risk.a), np.asarray(b.risk.a)[-len(a.risk.a):])
    assert len(a.user.bb.codes.a) <= 6 and len(a.user.m80.a) <= 16 and len(a.vs.a) <= 1500


@needs_models
def test_transcribe_equals_streaming_and_accepts_arrays_and_paths(tmp_path):
    import soundfile as sf
    import vesperasr as V
    rt = V.VesperASR(MODELS, device="cpu", warmup=False)
    t = np.arange(16000 * 4) / 16000.0
    x = (0.2 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 2.5 * t) > 0)).astype(np.float32)
    s = rt.stream("balanced"); ref = []
    for k in range(0, len(x), 8960):
        ref += s.push(x[k:k + 8960])
    ref += s.finish()
    r = rt.transcribe(x)
    assert [type(e) for e in r.events] == [type(e) for e in ref] and [e.t for e in r.events if hasattr(e, "t")] == [e.t for e in ref if hasattr(e, "t")]
    assert r.text == " ".join(w.text for w in r.words)
    sf.write(tmp_path / "a.wav", x, 16000)
    assert rt.transcribe(tmp_path / "a.wav").text == r.text
    sf.write(tmp_path / "b.wav", x, 8000)
    with pytest.raises(ValueError, match="16 kHz"):
        rt.transcribe(tmp_path / "b.wav")


@needs_models
def test_device_choice_is_explicit():
    import vesperasr as V
    with pytest.raises(ValueError, match="device must be"):
        V.VesperASR(MODELS, device="tpu", warmup=False)
    rt = V.VesperASR(MODELS, device="cpu", warmup=False)
    assert rt.dev == "cpu" and not rt.gpu_enc
    import torch
    if torch.cuda.is_available():
        try:
            g = V.VesperASR(MODELS, device="cuda", warmup=False)
        except RuntimeError as e:
            assert "encoder cannot use the GPU" in str(e)
        else:
            assert g.gpu_enc and "encoder on GPU" in g.info


@pytest.fixture(autouse=True)
def _release_gpu_memory():
    """each test loads its own runtime; free the previous one's GPU memory (CUDA-graph encoder + its fallback hold a few GB) before the next loads"""
    yield
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@needs_models
@pytest.mark.skipif(not _gpu(), reason="no CUDA device")
def test_turn_head_reads_the_same_on_cpu_and_gpu():
    """the same class runs on both devices, including after the attention window has slid and the cache has been trimmed"""
    import torch
    from vesper_turn import TurnNetwork
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    torch.set_num_threads(1)
    b = torch.load(MODELS / "vesperturn_int8.pt", map_location="cpu", weights_only=True)
    sizes = [14] * 30 + [2, 13, 28, 14, 300, 14, 3]
    x = _turn_inputs(torch, 1, sum(sizes))
    a = _turn_run(torch, TurnNetwork(b, "cpu", 40), x, sizes, "cpu")
    c = _turn_run(torch, TurnNetwork(b, "cuda", 40), x, sizes, "cuda")
    for k in a:
        assert float((a[k] - c[k]).abs().mean()) < 5e-3 and float((a[k] - c[k]).abs().max()) < 0.2, k


@needs_models
def test_graph_turn_head_matches_plain_including_oversized_calls():
    """the CUDA-graph turn head follows the plain one over recorded sizes, unrecorded sizes, window shifts and a call larger than the cache slack"""
    import torch
    from vesper_turn import TurnNetwork, GraphTurnNetwork
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    b = torch.load(MODELS / "vesperturn_int8.pt", map_location="cpu", weights_only=True)
    ref, net = TurnNetwork(b, "cuda", 40), GraphTurnNetwork(b, "cuda", 40)
    sizes = [14] * 30 + [2, 13, 28, 14, 14, 300, 14, 14, 14, 3, 14, 14, 14]
    x = _turn_inputs(torch, 2, sum(sizes))
    a, c = _turn_run(torch, ref, x, sizes, "cuda"), _turn_run(torch, net, x, sizes, "cuda")
    for k in a:
        assert float((a[k] - c[k]).abs().mean()) < 5e-3 and float((a[k] - c[k]).abs().max()) < 0.2, k


@needs_models
def test_threshold_policy_is_a_stream_option():
    import vesperasr as V
    from vesper_send_policy import EOT_THRESHOLD, SendPolicy, ThresholdPolicy
    rt = V.VesperASR(MODELS)
    assert isinstance(rt.stream().policy, SendPolicy)
    s = rt.stream(policy="threshold")
    assert isinstance(s.policy, ThresholdPolicy) and s.policy.eot_threshold == EOT_THRESHOLD
    assert rt.stream(policy="threshold", eot_threshold=0.7).policy.eot_threshold == 0.7
    for kw in (dict(policy="threshold", preset="snappy"), dict(policy="threshold", threshold=0.4), dict(eot_threshold=0.6),
               dict(policy="threshold", eot_threshold=1.0), dict(policy="other")):
        with pytest.raises(ValueError):
            rt.stream(**kw)
    with pytest.raises(SystemExit):
        V.main([str(MODELS), str(MODELS / "no_such_file.wav"), "--preset", "balanced", "--threshold", "0.5"])



def _words(pieces, close=True):
    """feed RNN-T pieces through WordStream one frame each -> [(text, written)]"""
    from vesperasr import WordStream
    vocab = sorted(set(pieces)); ws = WordStream(vocab)
    _, out = ws.feed([(vocab.index(p), i, 0.0) for i, p in enumerate(pieces)])
    out += ws.close() if close else []
    return [(w[0], w[4]) for w in out]


def test_text_keeps_apostrophes_and_the_written_form_keeps_punctuation():
    got = _words(["▁G", "rea", "t", "▁we", "'", "re", "▁", "do", "i", "ng", ",", "▁so", "▁your", "s", "el", "f", "?", "▁", "<en-US>"])
    assert got == [("Great", "Great"), ("we're", "we're"), ("doing", "doing,"), ("so", "so"), ("yourself", "yourself?")]
    assert _words(["▁dogs", "'", "▁bark"]) == [("dogs", "dogs'"), ("bark", "bark")]           # only an apostrophe inside a word is text


def test_written_form_places_marks_the_same_way_in_every_language():
    assert _words(["▁", "¿", "Qu", "é", "▁tal", "?"]) == [("Qué", "¿Qué"), ("tal", "tal?")]
    assert _words(["▁क", "ि", "▁है", "।"]) == [("कि", "कि"), ("है", "है।")]          # a vowel sign is part of the word's spelling
    assert _words(["▁3", ".", "5", "▁now", "▁", "-", "▁then", "。"]) == [("35", "3.5"), ("now", "now -"), ("then", "then。")]


def test_written_form_never_revises_a_closed_word():
    from vesperasr import WordStream
    vocab = ["▁okay", "?", "▁next"]; ws = WordStream(vocab)
    ws.feed([(0, 0, 0.0), (1, 1, 0.0), (1, 2, 0.0)])                  # a doubled mark is written once
    assert [w[4] for w in ws.close()] == ["okay?"]
    _, closed = ws.feed([(1, 3, 0.0), (2, 4, 0.0)])                   # a mark after its word was closed (sent) is dropped
    assert closed == [] and ws.close()[0][4] == "next"


def test_punctuated_defaults_to_the_text():
    from vesperasr import Transcript, Word
    w = Word("hi", 0.0, 0.1, 0.1)
    assert w.punctuated == "hi" and Transcript(0.0, 0.0, "hi", None, [], [w]).punctuated == "hi"
