# VesperASR

Streaming speech recognition for voice agents that also decides when the user has finished talking. It is built on NVIDIA's Nemotron 3.5 ASR Streaming 0.6B, which stays frozen: the speech recognition is Nemotron's, and VesperASR adds about 98M parameters of small heads that read its internal features and the audio every 20 ms.

One `push(audio)` call returns the transcript and a few events: when to send the words to your LLM early, when to let the reply speak, when to drop a reply because the user kept going, and when the user means to cut in (a "mm-hm" does not count). Each word also carries a whisper score. You bring your own LLM and TTS; there is no echo cancellation, so use headphones or your own.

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

On the TurnBench v2 leaderboard (hidden test set, 8 December 2026) it is 3rd of 13 for end of turn and 4th of 13 for interruption; the interruption entry uses a benchmark readout described in the write-up.

English only for now, trained on two-person conversations.

- Code, results, presets, Pipecat setup and the TurnBench write-up: https://github.com/Xsysrith/VesperASR
- Model files: https://huggingface.co/Xsysrith/VesperASR
- Demo video (45 s): https://www.youtube.com/watch?v=iAGSRQjhzHE

Code and VesperASR heads are MIT. The Nemotron-derived model files are under NVIDIA's OpenMDW-1.1 licence.
