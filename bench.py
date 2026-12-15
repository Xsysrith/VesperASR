"""Speed of this machine: python bench.py MODELS speech.wav [--cpu|--gpu] [--seconds 90]

Streams the first N seconds of a 16 kHz mono recording in 280 ms blocks (what a live call pushes) and reports, per device:
  block   time of one push; the real-time factor is the sum over the recording divided by its length, and `late` is the share of
          blocks that took longer than the audio they carried (a live loop falls behind on those)
  probe   time of the fast tail decode a send uses (see README, "Fast ASR-ready path")
  flush   time of finish(), the tail decode at the end of a stream
"""
import sys, time
from pathlib import Path
import numpy as np, soundfile as sf
import vesperasr as V


def main():
    a = sys.argv[1:]; opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
    if len(a) < 2 or a[0].startswith("--") or a[1].startswith("--"):
        sys.exit(__doc__.splitlines()[0])
    x, rate = sf.read(a[1], dtype="float32", always_2d=True)
    if rate != 16000:
        sys.exit(f"{a[1]} is {rate} Hz: resample to 16 kHz first")
    x = x[:, 0][:int(16000 * float(opt("--seconds", 90)))]
    rt = V.VesperASR(a[0], device="cuda" if "--gpu" in a else "cpu" if "--cpu" in a else "auto",
                     vocalization=any(Path(a[0]).rglob("vespervocalization_int8.pt")))
    s = rt.stream("instant"); blk, pr, ct = 4480, [], []
    for k in range(0, len(x), blk):
        t = time.perf_counter(); s.push(x[k:k + blk]); ct.append(time.perf_counter() - t)
        if k:                                          # the fast tail decode a send would run at this point
            t = time.perf_counter(); s.user.bb.probe(min(len(x), k + blk) / 16000.0); pr.append(time.perf_counter() - t)
    t = time.perf_counter(); s.finish(); fl = time.perf_counter() - t
    ct, pr = np.array(ct) * 1000, np.array(pr) * 1000
    print(rt.info)
    print(f"block  median {np.median(ct):.0f} ms  p99 {np.percentile(ct, 99):.0f} ms  late {100 * (ct > blk / 16).mean():.1f}%  real-time factor {ct.sum() / 1000 / (len(x) / 16000):.2f}x")
    print(f"probe  median {np.median(pr):.0f} ms  p99 {np.percentile(pr, 99):.0f} ms")
    print(f"flush  {fl * 1000:.0f} ms")


if __name__ == "__main__":
    main()
