"""Make the TurnBench v2 probability files from the released model, on the development set or any folder of TurnBench parquet shards.

    pip install pyarrow huggingface_hub torchaudio
    python get_models.py --turnbench
    hf auth login                               # the dev set is gated: ask for access on its Hugging Face page first
    python turnbench_run.py --out turnbench_out
    # then, in a checkout of the TurnBench repository, score turnbench_out/probs-eot.json and probs-int.json

Each speaker of each conversation is streamed as the user through the released runtime. The turn network then runs again hearing the
other channel's audio too, which the benchmark allows and the live runtime does not do (it reads only when the agent speaks); that needs
two small extra layers, turnbench_twoside_int8.pt. The recognizer also takes every early look at the unfinished audio, not only those near
a decision. The files:

  probs-eot.json  the end-of-turn readouts of both speakers through the combiner in turnbench_combiner.py
  probs-int.json  the floor forecast, averaged between the two-sided run and one that hears nothing of the other side

It is slower than a live stream. Finished conversations are kept in
<out>/frames, so an interrupted run resumes; use a new --out after changing models.
"""
import argparse
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import turnbench_combiner as C
import vesper_turn
import vesperasr as V

FPS = 50
BLOCK = 16000                                    # 1 s of audio a push: nothing here is live, and fewer, larger calls are much faster
CHUNK = 1024                                     # frames a call of the two-sided pass


def readouts(out, n):
    """the network's outputs for n frames as the columns of turnbench_combiner.COLS"""
    logit = lambda p: torch.log(p.clamp(1e-5, 1 - 1e-5) / (1 - p.clamp(1e-5, 1 - 1e-5)))
    one = lambda x: x.reshape(n, -1)[:, 0]
    floor, following, future = out["floor"], out["next"], out["future"]
    user, other = floor[:, 0, :3].mean(-1), floor[:, 1, :3].mean(-1)
    columns = (out["event"][:, 0], out["event"][:, 1], one(out["now"]),
               torch.sigmoid(logit(other / (user + other + 1e-4))),                 # the other side's share of what comes
               floor[:, 0, 2:].mean(-1),                                            # floor the user will hold
               one(out["cut_off"]),
               (following[:, 0] + following[:, 2]) / (following[:, :4].sum(-1) + 1e-6),
               1 - future[:, 2:4].mean(-1))                                         # quiet from the user 0.6-2 s ahead
    return torch.stack([c.float() for c in columns], 1).clamp(0, 1).cpu().numpy()


class Tap:
    """stands in for the turn network's step while one speaker streams as the user: runs it hearing nothing of the other side, and keeps
    the inputs, so the two-sided run can follow once both speakers' inputs are known"""

    def __init__(self, net):
        self.step = net.step

    def reset(self):
        self.alone, self.calls, self.struct = [], [], V.Struct()

    def __call__(self, mel, vad, stf, nem, state, frames=None, probes=None):
        self.calls.append((mel, vad, stf, nem, frames, probes))
        silent = vad.clone(); silent[:, 1] = 0
        user = (vad[:, 0] * 255).round().cpu().numpy()
        shape = torch.tensor(np.stack([self.struct.step(v, 0) for v in user]).astype(np.float32), device=stf.device)
        out = self.step(mel, silent, shape, nem, state, frames, probes)
        self.alone.append(readouts(out, nem.shape[0]))
        return out


def voice(rt, audio):
    """the other speaker's voice activity, 0..255 per 32 ms, as the runtime's own detector gives it"""
    return V.Vad(rt.vad_sess).push(audio)


def speaker(rt, tap, user, partner_vad):
    """one speaker streamed as the user -> (readouts hearing nothing else, the turn network's inputs call by call)"""
    tap.reset()
    stream = rt.stream(standby=None, history_s=None)
    stream.tail = V.TailProbes(onset=10 ** 12, trail=10 ** 12)                       # every early look, not only those near a decision
    stream._mark_agent = lambda: stream.agent_v.extend(
        (partner_vad[k] if k < len(partner_vad) else 0) for k in range(len(stream.agent_v), len(stream.user.v)))
    for a in range(0, len(user), BLOCK):
        stream.push(user[a:a + BLOCK])
    stream.finish()
    return np.concatenate(tap.alone), tap.calls


def two_sided(net, mine, theirs):
    """the turn network over one speaker's inputs, with the other speaker's mel, recognizer features and early looks"""
    assert [c[0].shape[1] for c in mine] == [c[0].shape[1] for c in theirs], "the two channels must have the same length"
    state, res, a, ends = net.new_state(), [], 0, np.cumsum([c[0].shape[1] for c in mine])
    while a < len(mine):
        b = max(int(np.searchsorted(ends, (ends[a - 1] if a else 0) + CHUNK, "right")), a + 1)
        mel, vad, stf, nem, frames, probes = join(mine[a:b])
        mel2, _, _, nem2, _, probes2 = join(theirs[a:b])
        out = net.step(torch.stack([mel[0], mel2[0]]), vad, stf, torch.cat([nem[:, :513], nem2[:, :513]], -1), state, frames, probes,
                       two_sided=True, other_probes=probes2)
        res.append(readouts(out, nem.shape[0]))
        a = b
    return np.concatenate(res)


def join(calls):
    """several calls' inputs as one: (mel, vad, stf, nem, chunk frames, probes). Each frame's index into the chunk frames or probes
    (-1: none) moves up by what the earlier calls brought"""
    mel, vad, stf, nem = (torch.cat([c[i] for c in calls], dim) for i, dim in enumerate((1, 0, 0, 0)))

    def gather(k):
        parts, index, offset = [], [], 0
        for c in calls:
            n, got = c[3].shape[0], c[k]
            if got is None:
                index.append(torch.full((n,), -1, dtype=torch.long, device=nem.device))
                continue
            index.append(torch.where(got[-1] >= 0, got[-1] + offset, got[-1]))
            parts.append(got[:-1]); offset += got[0].shape[0]
        return None if not parts else (*(torch.cat(x) for x in zip(*parts)), torch.cat(index))

    return mel, vad, stf, nem, gather(4), gather(5)


def load(raw):
    """one channel's file bytes -> (16 kHz mono float32, seconds)"""
    y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    y = y if y.ndim == 1 else y.mean(1)
    seconds = len(y) / sr
    if sr != 16000:
        import torchaudio
        y = torchaudio.functional.resample(torch.from_numpy(y), sr, 16000).numpy()
    return y, seconds


def conversations(data):
    import pyarrow.parquet as pq
    if data is None:
        from huggingface_hub import snapshot_download
        data = snapshot_download("mundo-ai/turn-benchmark-dev", repo_type="dataset", allow_patterns="*.parquet")
    shards = sorted(Path(data).rglob("*.parquet"))
    if not shards:
        raise SystemExit(f"no parquet files under {data}")
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=1, columns=["conversation_id", "speaker_1_audio", "speaker_2_audio"]):
            for row in batch.to_pylist():
                yield str(int(row["conversation_id"])), [row["speaker_1_audio"]["bytes"], row["speaker_2_audio"]["bytes"]]


def write_probs(out, results):
    """one TurnBench probabilities file per task from {task: {conversation id: [speaker 1, speaker 2]}}"""
    for task, entries in results.items():
        probs = [dict(conversation_id=cid, speaker_1=dict(prob=[float(f"{v:.7g}") for v in p[0]]), speaker_2=dict(prob=[float(f"{v:.7g}") for v in p[1]]))
                 for cid, p in sorted(entries.items(), key=lambda kv: int(kv[0]))]
        path = Path(out) / f"probs-{task}.json"
        path.write_text(json.dumps(dict(schema_version=1, task=task, frame_rate_hz=float(FPS), probs=probs), separators=(",", ":")))
        print(f"wrote {path} ({len(probs)} conversations)")


def fit(p, n):
    """exactly n values in 0..1"""
    p = np.clip(np.nan_to_num(p[:n]), 0.0, 1.0)
    return p if len(p) == n else np.concatenate([p, np.full(n - len(p), p[-1] if len(p) else 0.0)])


def files(chs, alone, vads, seconds):
    """one conversation's readouts -> {task: [speaker 1, speaker 2]} at 50 frames a second"""
    n = int(math.floor(seconds * FPS))
    T = max(len(c) for c in chs)
    kv = np.floor((np.arange(T) + 1) * 0.02 / 0.032 + 1e-9).astype(int) - 1
    vad = np.stack([np.asarray(v)[np.clip(kv, 0, len(v) - 1)] for v in vads], 1).astype(np.float32) / 255.0
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    eot = C.end_of_turn(chs[0], chs[1], vad)
    int_ = [1 / (1 + np.exp(-(logit(a[:, 4].astype(np.float64)) + logit(b[:, 4].astype(np.float64))) / 2)) for a, b in zip(chs, alone)]
    return {"eot": [fit(p, n) for p in eot], "int": [fit(p, n) for p in int_]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder of TurnBench parquet shards (default: download the dev set)")
    ap.add_argument("--out", default="turnbench_out")
    ap.add_argument("--models", default=str(Path(__file__).with_name("models")))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many conversations (the files then do not cover the set)")
    a = ap.parse_args()
    out = Path(a.out); frames = out / "frames"; frames.mkdir(parents=True, exist_ok=True)
    rt = V.VesperASR(a.models, device=a.device, vocalization=False)
    bundle = torch.load(Path(a.models) / "vesperturn_int8.pt", map_location="cpu", weights_only=True)
    bundle["members"][0]["int8"].update(torch.load(Path(a.models) / "turnbench_twoside_int8.pt", map_location="cpu", weights_only=True))
    both = vesper_turn.TurnNetwork(bundle, rt.turn.dev, V.WIN)
    tap = Tap(rt.turn.net); rt.turn.net.step = tap
    results = {"eot": {}, "int": {}}
    t0, done = time.time(), 0.0
    for n, (cid, raw) in enumerate(conversations(a.data)):
        if a.limit and n >= a.limit:
            break
        f = frames / f"{cid}.npz"
        if not f.exists():
            audio, seconds = zip(*(load(r) for r in raw))
            vads = [voice(rt, x) for x in audio]
            alone, calls = zip(*(speaker(rt, tap, audio[u], vads[1 - u]) for u in (0, 1)))
            chs = [two_sided(both, calls[u], calls[1 - u]) for u in (0, 1)]
            np.savez(frames / f"{cid}.tmp.npz", ch0=chs[0], ch1=chs[1], alone0=alone[0], alone1=alone[1], vad0=vads[0], vad1=vads[1], seconds=seconds[0])
            (frames / f"{cid}.tmp.npz").replace(f)
            done += 2 * seconds[0]
            print(f"conversation {cid}: {done / (time.time() - t0):.2f}x real time", flush=True)
        z = np.load(f)
        got = files([z["ch0"], z["ch1"]], [z["alone0"], z["alone1"]], [z["vad0"], z["vad1"]], float(z["seconds"]))
        for task in results:
            results[task][cid] = got[task]
    write_probs(out, results)


if __name__ == "__main__":
    main()
