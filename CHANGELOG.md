# Changelog

## 1.0.3 (2026-12-15)

### A new model: VesperASR-Adaptive-EOU
The turn model is new (model files 1.0.2). The previous model, VesperASR-0.7B-EOU (model files 1.0.1), stays available with release 1.0.2.

- **Better turn detection.** TurnBench v2 hidden test AUC at +200 ms: end of turn 0.872 (VesperASR-0.7B-EOU: 0.823), interruption 0.831 (0.801), 6th of 16 on both on 15 December 2026. Dev: 0.864 / 0.832 (0.815 / 0.807).
- Trained partly on audio passed through a simulated phone line, recognizer included. VesperASR-0.7B-EOU had no such augmentation.
- **A fifth of the size.** One 20M-parameter network replaces a 98M ensemble, and it looks into the audio the recognizer has not finished yet.
- **Words reach your LLM much sooner:** a median 0.33 to 0.37 s after a finished sentence, against 0.43 to 1.27 s for VesperASR-0.7B-EOU. The price is extra LLM calls (0.8 to 1.6 per turn end, by preset; see [Early sends](README.md#early-sends)); `send_now=0` turns early sends off.
- **Presets refit.** The reply starts sooner on average, with slightly more cut-ins.
- **Heavier to run:** 0.32x real time on an i7-12700F and 0.09x on an RTX 5070, against 0.24x and 0.07x for VesperASR-0.7B-EOU.

### Also new
- `turnbench_run.py` recreates the TurnBench dev files from the new model (files 1.0.2) (`get_models.py --turnbench`); score them with TurnBench's scorer.
- A CPU encoder file, about 1.1x faster and up to 1.4 GB lighter in RAM (`get_models.py --cpu`).
- About 0.7 GB less GPU memory.
- `demo.py --threshold 0.5` runs the hold-or-complete mode.
- `stream.hazards` column 3 is now the take-over output, which ranks interruptions better than column 2. Barge-in still reads column 2.
- `stream.policy.report_startup(seconds)` tells the send timing how long your reply takes to start.
- Removed four stream settings that had no effect: `reply=`, `eps=`, `ramp=` and `cap_s=`.

### Fixed
- **GPU: streams on different threads could crash or give wrong results.**
- A stream that hit an error, or is used from two threads at once, now says so. Bad settings and bad input get a clear error or are handled.
- `python vesperasr.py` and `bench.py` work on a `--no-whisper` download.
- The demo rejects impossible delays and reports a bad microphone index.
- Pipecat: no more deprecated failure call (needs 1.18 or later).

### Security
- Model files are loaded with `weights_only=True`, and `torch>=2.6` is required: older versions can run code from a crafted file.
- `get_models.py` stops a download that is too large or stalls.

Update with `pip install -U vesperasr`, then run `python get_models.py`: the model files change.

## 1.0.2, 2026-12-10

### Fixed
- The send policy received the `risk` signal inverted.
- The README's preset, threshold, barge-in and headline figures are re-measured on the shipped runtime. The preset table had been computed from signals that differ from the runtime's, and described `balanced` as faster than it is.

The model files are unchanged and stay at 1.0.1. Update with `pip install -U vesperasr`, or `git pull` in a clone.

## 1.0.1, 2026-12-08

First public release.
