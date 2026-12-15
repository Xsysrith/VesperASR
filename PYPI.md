# VesperASR

Streaming speech recognition for voice agents that also decides when the user has finished talking. The model, **VesperASR-Adaptive-EOU** (end of utterance), waits by what you said and how you said it instead of a fixed silence timer. The speech recognition is NVIDIA's Nemotron 3.5 ASR Streaming 0.6B, frozen; VesperASR adds about 20M parameters of heads that read its internal features.

One `push(audio)` call returns the transcript and a few events: when to send the words to your LLM early, when to let the reply speak, when to drop a reply because the user kept going, and when the user means to cut in (a "mm-hm" does not count). Each word also carries a whisper score. You bring your own LLM and TTS; there is no echo cancellation, so use headphones or your own.

On the default preset, your words reach your LLM a median 0.33 s after a finished sentence, the reply may start at 0.83 s, and it cuts into 3% of mid-thought pauses (held-out English conversations). Five presets trade speed for patience, and a single-threshold hold-or-complete mode is there if you want one switch. Runs on a CPU or an NVIDIA GPU.

```
pip install "vesperasr[cpu,mic]"       # or vesperasr[gpu] after installing a CUDA build of torch
vesperasr-models                       # downloads and verifies the model files into ./models
vesperasr-demo models                  # talk into the microphone
```

```python
from vesperasr import VesperASR

rt = VesperASR("models")
stream = rt.stream("balanced")
for block in audio_blocks:             # float32, mono, 16 kHz
    for ev in stream.push(block):
        print(ev)
```

It also works as a Pipecat speech-to-text service that makes the turn decisions (`pip install "vesperasr[pipecat]"`).

On the TurnBench v2 leaderboard (hidden test set) our first entry, VesperASR-0.7B-EOU (model files 1.0.1, not the current model), scored 0.823 AUC for end of turn and 0.801 for interruption at +200 ms: 3rd and 4th of 13 on 8 December 2026, and 5th and 6th of 15 at the latest check, 14 December 2026, after newer entries from others. The interruption entry uses a benchmark readout described in the write-up.

Turn timing is trained and tested on two-person English conversations; other languages are untested.

- Code, results, presets, Pipecat setup and the TurnBench write-up: https://github.com/Xsysrith/VesperASR
- Model files: https://huggingface.co/Xsysrith/VesperASR
- Demo video (45 s): https://www.youtube.com/watch?v=iAGSRQjhzHE

Code and VesperASR heads are MIT. The Nemotron-derived model files are under NVIDIA's OpenMDW-1.1 licence.
