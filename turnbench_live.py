"""What the 1.0.3 runtime with the new model (files 1.0.2) scores on TurnBench v2 when it hears one speaker only, as it would run live (the "Live, user audio only" rows of the README).

    python get_models.py
    hf auth login                               # the dev set is gated: ask for access on its Hugging Face page first
    python turnbench_live.py --out turnbench_live
    # then score turnbench_live/probs-eot.json and probs-int.json as in TURNBENCH.md

Each speaker of each conversation is pushed alone into `rt.stream("balanced")`, with the other channel never heard. The files hold the runtime's own
outputs per 20 ms frame: `stream.hazards` column 0 (end of turn) and column 3 (the take-over output), at the early looks the runtime chooses for itself.
Nothing is combined, averaged or fitted. It takes about as long as the audio does on a CPU and a few times faster on a GPU.
"""
import argparse
import time
from pathlib import Path

import numpy as np

import turnbench_run as T
import vesperasr as V


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder of TurnBench parquet shards (default: download the dev set)")
    ap.add_argument("--out", default="turnbench_live")
    ap.add_argument("--models", default=str(Path(__file__).with_name("models")))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many conversations (the files then do not cover the set)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rt = V.VesperASR(a.models, device=a.device, vocalization=False)
    results = {"eot": {}, "int": {}}
    t0, done = time.time(), 0.0
    for n, (cid, raw) in enumerate(T.conversations(a.data)):
        if a.limit and n >= a.limit:
            break
        per = {"eot": [], "int": []}
        for r in raw:
            y, seconds = T.load(r)
            s = rt.stream("balanced", standby=None, history_s=None)      # standby off: it blanks the outputs in long silences
            for k in range(0, len(y), 1280):
                s.push(y[k:k + 1280])
            s.finish()
            h = np.stack(list(s.hazards)).astype(np.float32)
            frames = int(seconds * T.FPS)
            per["eot"].append(T.fit(h[:, 0], frames)); per["int"].append(T.fit(h[:, 3], frames))
            done += seconds
        for task in results:
            results[task][cid] = per[task]
        print(f"conversation {cid}: {done / (time.time() - t0):.1f}x real time", flush=True)
    T.write_probs(out, results)


if __name__ == "__main__":
    main()
