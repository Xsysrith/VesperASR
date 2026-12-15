<div align="center">

<h1>VesperASR</h1>

<h3>The listening half of a voice agent, handled in one runtime.</h3>

<p>Streaming transcription, turn timing, barge-in and whisper detection.<br>Your audio in, events out: bring your own LLM and TTS.</p>

<img alt="release v1.0.3" src="https://img.shields.io/badge/release-v1.0.3-2f6feb"> <a href="#turnbench-v2-leaderboard"><img alt="TurnBench v2 hidden test set, first entry, 8 December 2026: AUC 0.823 end of turn, 0.801 interruption" src="https://img.shields.io/badge/TurnBench%20v2%20test%2C%20first%20entry%2C%208%20Dec%202026-0.823%20end%20of%20turn%20%C2%B7%200.801%20interruption-2f6feb"></a> <img alt="python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab"> <a href="#licences"><img alt="licence: MIT code, OpenMDW-1.1 backbone" src="https://img.shields.io/badge/licence-MIT%20code%20%C2%B7%20OpenMDW--1.1%20backbone-555555"></a> <img alt="runs on CPU and NVIDIA GPU" src="https://img.shields.io/badge/runs%20on-CPU%20%C2%B7%20NVIDIA%20GPU-555555"> <img alt="user audio only" src="https://img.shields.io/badge/input-user%20audio%20only-555555"> <img alt="int8 heads" src="https://img.shields.io/badge/heads-int8-555555"> <a href="https://huggingface.co/Xsysrith/VesperASR"><img alt="Hugging Face: Xsysrith/VesperASR" src="https://img.shields.io/badge/Hugging%20Face-Xsysrith%2FVesperASR-ffd21e"></a> <a href="https://discord.gg/g3FhBJSSV3"><img alt="Discord: Xsysrith Dev" src="assets/discord_badge.svg"></a>

<p><a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#demo">Demo</a> · <a href="#choosing-a-preset">Presets</a> · <a href="#pipecat">Pipecat</a> · <a href="#whispers">Whispers</a> · <a href="#what-we-think-good-turn-detection-is">Our take</a> · <a href="#how-it-works">How it works</a> · <a href="#results">Results</a> · <a href="https://github.com/Xsysrith/VesperASR/releases">Releases</a></p>

<a href="https://www.youtube.com/watch?v=iAGSRQjhzHE"><img alt="Watch the 45-second demo on YouTube: a silence timer cuts in on a mid-thought pause, VesperASR waits and replies when you have finished." src="assets/demo_video.png" width="640"></a>

</div>

**A streaming speech recognizer that tells your voice agent when to answer.** One `push` call handles voice activity, transcription, turn ends and barge-ins, and even tells you when the user is whispering. Add your LLM and streaming TTS and you have a voice agent: no fixed silence timer, nothing to stitch together. No stack of separate models: one recognizer and a few small heads.

**Model:** VesperASR-Adaptive-EOU, 0.66B parameters in all: [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (frozen, 638M) plus 20M of VesperASR heads. EOU stands for end of utterance; adaptive, because the wait is not a fixed timer: it changes with what you said, how you said it and how the turn has gone.


<img alt="VesperASR: quick when you're done, patient when you're not. On 749 finished sentences and 600 mid-thought pauses, balanced sends your words a median 0.33 s after you finish, may start talking at 0.83 s and cuts in on 3.0% of mid-thought pauses; re-tuned Smart Turn 1.57 s and 5.5%; a 0.7 s silence timer 0.83 s and 21%. Full table below." src="assets/hero_light.png#gh-light-mode-only">
<img alt="VesperASR: quick when you're done, patient when you're not. On 749 finished sentences and 600 mid-thought pauses, balanced sends your words a median 0.33 s after you finish, may start talking at 0.83 s and cuts in on 3.0% of mid-thought pauses; re-tuned Smart Turn 1.57 s and 5.5%; a 0.7 s silence timer 0.83 s and 21%. Full table below." src="assets/hero_dark.png#gh-dark-mode-only">

<details>
<summary>The figure above as text</summary>

| System | Sends your words: median | Starts talking: median | average | slowest 1 in 10 | Still waiting after 2 s | Cuts in on a mid-thought pause |
|---|---|---|---|---|---|---|
| VesperASR, instant | 0.33 s | 0.37 s | 0.46 s | 0.91 s | 1.1% | 14% |
| VesperASR, snappy | 0.33 s | 0.41 s | 0.56 s | 1.11 s | 1.7% | 8.2% |
| VesperASR, balanced (default) | 0.33 s | 0.83 s | 0.97 s | 1.89 s | 8.3% | 3.0% |
| VesperASR, careful | 0.37 s | 1.19 s | 1.35 s | 2.68 s | 23% | 1.0% |
| VesperASR, patient | 0.33 s | 1.73 s | 1.76 s | over 3 s | 40% | 0.7% |
| VesperASR 1.0.2, balanced (previous release) | 0.49 s | 0.99 s | 1.04 s | 1.75 s | 6.7% | 2.5% |
| Smart Turn v3.2, re-tuned | 1.57 s | 1.57 s | 1.28 s | 1.82 s | 7.3% | 5.5% |
| Smart Turn v3.2, default settings | over 3 s | over 3 s | 1.82 s | over 3 s | 55% | 5.0% |
| VAP-2, re-tuned (user audio only) | 0.39 s | 0.39 s | 0.78 s | 2.54 s | 13% | 5.3% |
| silence timer, 0.1 s | 0.26 s | 0.26 s | 0.28 s | 0.42 s | <1% | 83% |
| silence timer, 0.7 s | 0.83 s | 0.83 s | 0.90 s | 1.06 s | 1.5% | 21% |
| silence timer, 2 s | 2.14 s | 2.14 s | 2.23 s | 2.53 s | 99% | <1% |
| a real person, same moments | | 1.15 s | | 2.33 s | 18% | |

Pauses whose words could go either way (500 where the speaker went on, 421 where they had stopped):

| System | Went on: cut in | Had stopped: answered after (median) | Still silent at 3 s |
|---|---|---|---|
| VesperASR, balanced | 12% | 1.08 s | 1.7% |
| Smart Turn v3.2, re-tuned | 22% | 1.48 s | 1.9% |
| Smart Turn v3.2, default settings | 22% | 2.48 s | 50% |
| VAP-2, re-tuned (user audio only) | 24% | 0.46 s | 4.8% |
| silence timer, 0.7 s | 37% | 0.88 s | 0.7% |
| silence timer, 2 s | 5.0% | 2.18 s | 7.6% |

Times run from the end of the last word; no reply by 3 s counts as 3 s. Real people started a median 1.15 s after it. Cases: held-out two-person English conversations, 749 finished sentences the partner answered and 600 mid-thought pauses; every system hears only the user. VesperASR is the runtime's own policy replayed over its recorded outputs with 33 ms of compute added. Sends are your words reaching your LLM, which nobody hears; other systems decide once, so their send is their reply; their settings were picked on other held-out sessions. VAP-2 was trained partly on one of the two corpora (Open Yap).

Development-set benchmark (TurnBench v2 dev, AUC at +200 ms): 0.864 end of turn, 0.832 interruption, see [Results](#dev-set-benchmark) and the [write-up](TURNBENCH.md).

</details>

## What we think good turn detection is

We started from what a good listener does. When you finish a sentence, they answer almost at once. When you stop halfway through a thought, they give you room. If you have been losing your thread, they hang on a little longer even after something that sounds complete. So the wait is not a fixed time: it depends on what you said, how you said it and how the turn has gone, and the aim is the shortest wait that is still unlikely to cut you off.

The obvious route is to predict who speaks next and act on it. But recorded conversations show what people did, hesitations and distractions included, not how long a considerate listener needed to wait. In an early test on our held-out conversations, replying once the forecast risk was low enough caught many finished turns quickly but waited long on the ones it was unsure about (about 1.6 s on average at a 10% cut-in rate, the slowest tenth held at the 3 s cap).

So the forecast became an input, and the wait is shaped on top of it. We begin with what really happened after each pause, then have a language model judge whether a considerate listener would have waited less or longer there. That judgement matters as much as the aim itself. The aim alone does not say how long that wait should be; these ratings decide it, pause by pause. They are our design choice, not a measured human preference.

Time is not the only cost. An agent can prepare a reply before it is sure, as long as nobody hears it and few LLM and TTS calls are thrown away. That is why there are two decisions: your words are sent early, the voice starts when the wait is over, and going on cancels both. What feels right also depends on your voice, your LLM's speed and your users, so there are [presets](#choosing-a-preset): try them and keep the one that feels most natural.

All of this has to work with what a voice agent actually has: the user's audio, the transcript and when its own voice is playing. The other party is a synthetic voice with its own intonation, delays and intent, and when it starts is the agent's own decision, so there is no second person to listen to. Heard live on the user's audio alone, VesperASR scores highest of the systems we could run that way, a little ahead of VAP-2 ([comparison](#dev-set-benchmark)).

[TurnBench v2](https://turnbench.sesame.com) measures one part of this, and measures it well: causal probabilities at hidden decision points, 200 ms after a pause, treating positives and negatives alike. It does not measure what an agent does with those probabilities: how long you then wait, how much patience an unfinished thought gets and how many calls are wasted. That is what the send policy and its presets are for.

## Why use it

| | A silence timer or VAD endpointer | VesperASR |
|---|---|---|
| **When it answers** | After a fixed quiet period, the same for "my number is five five five..." and "thanks, that's all" | Per frame, from what was said and how it sounded: a finished sentence is sent a median 0.33 s after the last word on `balanced` (figures above) |
| **Wrong guesses** | Cut people off, or wait too long to be safe | A premature send is cancelled and resent whole, and the reply is held back until the commit; you pick the trade with one preset |
| **Barge-in** | Separate model, or guess from VAD | The same pass: `Interrupt` fires while the agent speaks, for a real interruption and not for a backchannel. Optional `Duck` / `Unduck` events lower and restore your TTS volume meanwhile |
| **Whispers** | Not part of it | Each word carries a whisper score and the transcript has whisper segments |

It sits on NVIDIA's Nemotron streaming ASR, frozen and unchanged, with small heads that read its encoder features.

```python
from vesperasr import VesperASR, Commit, Cancel, Interrupt, Transcript

rt = VesperASR("models")                         # GPU if torch sees one, else CPU
stream = rt.stream("balanced")                    # instant | snappy | balanced | careful | patient

for block in microphone_blocks():                # float32 mono 16 kHz, any length
    stream.tts_playing = tts.playing             # True while your agent's voice is playing
    for ev in stream.push(block):
        if isinstance(ev, Transcript):  job = start_llm(ev.text)       # the user looks done: start now, keep the output back
        elif isinstance(ev, Commit):    release(job)                   # now start talking
        elif isinstance(ev, Cancel):    job = cancel(job)              # they went on: drop it
        elif isinstance(ev, Interrupt): stop_tts()                     # they are talking over the agent
```

Try it in your terminal in a minute: `python demo.py models` (see [Demo](#demo)).

## Install

With pip (add `gpu` instead of `cpu` for an NVIDIA GPU, after installing a CUDA build of torch from [pytorch.org](https://pytorch.org); `mic` adds `sounddevice` for the microphone demo; `pipecat` adds Pipecat):

```
pip install "vesperasr[cpu,mic]"
vesperasr-models                                                 # downloads and verifies the model files into ./models
vesperasr-demo models                                            # try it: talk into the microphone
```

Then `from vesperasr import VesperASR` works anywhere. Or clone the repository:

```
git clone https://github.com/Xsysrith/VesperASR && cd VesperASR
pip install -r requirements.txt                              # CPU; for an NVIDIA GPU: pip install -r requirements-gpu.txt instead
python get_models.py                                              # downloads and verifies the model files into ./models
python demo.py models                                             # try it: talk into the microphone
pytest -q test_policy.py test_runtime.py                          # optional smoke test (needs pytest)
```

Python 3.10 or newer. The model files are on the Releases page and on [Hugging Face](https://huggingface.co/Xsysrith/VesperASR) (`get_models.py` fetches them from the release; `--cpu`, for a machine without an NVIDIA GPU, fetches the CPU encoder in place of the GPU files, `--no-whisper` the optional whisper head); this repository holds the code, the Silero voice detector and the front-end assets. Keep all model files from the same release together: the runtime warns if their versions differ. The `.pt` files are PyTorch pickles, so load only files from the official release; `get_models.py` checks their SHA-256 sums.

| Release file | What it is |
|---|---|
| `encoder_taps_mixed_int8_fp16w.onnx` and `.data` | Nemotron streaming encoder, int8 with fp16 weights, with the tap outputs the heads read; used on a GPU |
| `encoder_taps_cpu.onnx` and `.data` | The same encoder with 8-bit weights, used on a CPU: faster and lighter at about the same word error rate (`make_cpu_encoder.py` regenerates it) |
| `encoder_taps_gpu.onnx` | The same encoder arranged to run faster on a GPU; it reads the weights of the first file, so keep them together (`make_gpu_encoder.py` regenerates it) |
| `decoder.int8.onnx`, `joiner.int8.onnx` | The ASR decoder and joiner |
| `vesperturn_int8.pt` | VesperTurn head, one network, int8 |
| `turnbench_twoside_int8.pt` | Two small layers that only `turnbench_run.py` uses (`get_models.py --turnbench`) |
| `vespersend.pt` | The send policy: a send network per preset, the commit network and backstop shared by all presets (57,902 parameters in all) |
| `vespervocalization_int8.pt` | VesperVocalization head (optional, see [Whispers](#whispers)) |

## Demo

Watch the 45-second video first: [VesperASR on YouTube](https://www.youtube.com/watch?v=iAGSRQjhzHE). It was recorded with version 1.0.1; the idea is the same, and the current model is newer. To try it yourself:

```
python demo.py models                  # live: talk or whisper into the microphone (Ctrl+C to stop)
python demo.py models --wav file.wav   # a 16 kHz recording of your own, played in real time (--fast: unpaced)
```

The demo talks to a simulated LLM and TTS with adjustable delays, on the `balanced` preset unless you pick another. It shows your words coloured by whisper score, how close the reply is to starting and what it is waiting for, and the conversation: when each turn was sent, cut-ins, backchannels and how many calls were dropped silently.

Keys: `h` help, `p`/`P` cycle the presets, `w` whisper colour, Left/Right earlier turns, Esc back to live, `1`-`8` simulated delays, `c` clear, Ctrl+C quit. `python demo.py --help` lists the options. It needs the model files in `models/`, and `sounddevice` for the microphone.

## Quick start

```
python vesperasr.py models user.wav [--preset balanced] [--gpu|--cpu]    # prints words, sends, transcripts and cancels
```

In Python:

```python
from vesperasr import VesperASR

rt = VesperASR("models")                              # device="auto": the GPU if torch sees one, else the CPU
stream = rt.stream("balanced")                        # a preset name
for block in audio_blocks:                            # the user's audio: float32, mono, 16 kHz, any block length
    stream.tts_playing = tts.playing                  # True while your agent's voice is playing
    for ev in stream.push(block):
        print(ev)
for ev in stream.finish():                            # at the end of the stream, a turn the user was still speaking in is sent
    print(ev)
```

**Offline (a whole recording):** `rt.transcribe("call.wav")` (a 16 kHz mono file or array) runs it through a fresh stream as fast as the hardware computes and returns `Transcription(text, words, events, punctuated)`. The words and events are those of pushing the same audio live (a test checks it), so the send policy is replayed over the file. It is the same streaming model, not a separate full-context one; `python vesperasr.py models call.wav` does the same from the command line.

**Punctuation.** `text` holds each word as it is spelled (letters, digits, apostrophes inside words, and the vowel and tone marks of scripts like Hindi or Thai), without punctuation. `punctuated` holds the same words as Nemotron wrote them, with its punctuation: `Great we're doing a demo so would you mind introducing yourself` next to `Great we're doing a demo, so would you mind introducing yourself?`. It is the model's own output, so it follows whatever language the ASR is set to, including `lang="auto"` when speech switches between languages, and words a user says aloud stay words ("put a comma here" is not turned into ","). It is informational: no decision reads it, so sends, commits and cancels are the same whichever you pass on. A mark the model writes only after its turn was sent is dropped rather than added to text you already have, so the last word of a turn often has none. The fast path (the default) catches more of them than `fast=False`. Nemotron punctuates casual speech sparingly, and rarely writes "!".

| Event | Meaning |
|---|---|
| `Word(text, start, end, release, whisper, punctuated)` | A transcript word. `release` is the stream time at which the runtime had the word: when its 560 ms encoder chunk closed, or, for the last words of a send, the time of the send (taken from the fast probe, see ASR ready). `punctuated` is the word as written, see Punctuation |
| `Send(t, risk, reason, act, why)` | The user looks done and the ASR has released every word: start the LLM now. `risk` is the policy's remaining doubt, `act` the dialogue-act reading of that ending and `why` what kind of pause the model reads it as (finished, finished then added more, mid-thought, trailed off) |
| `Transcript(t, ready, text, whisper, segments, words, punctuated)` | The text of that send with its whisper reading; arrives right after the `Send`. `punctuated` is the same words as written |
| `Commit(t, why)` | The send is confirmed: start talking. It comes with the `Send` or a little later, as the preset decides; later still when the thought sounds unfinished |
| `Cancel(t, committed)` | The user went on talking within 3 s of the send: drop the work started from the last send. The next `Send` carries the whole turn. `committed=False` means the send had not been confirmed, so nothing left the agent and the work can be dropped silently |
| `Interrupt(t, act)` | The user is talking over the agent and the INT head fired: stop the TTS now. Only fires while the agent is speaking |
| `Duck(t)` | Optional (`duck=True`). The user just made a sound while the agent speaks: lower your TTS volume |
| `Unduck(t)` | Optional. They went quiet without interrupting, or the agent stopped: restore the volume |

## Choosing a preset

Every pause gets two decisions. **Send** hands the words to your LLM; **Commit** says start talking. Both fire on the first silent frame where small networks, reading VesperTurn's outputs and the silence so far, have gathered enough confidence, and neither can fire before 0.16 s of silence or after 3 s. Silence is counted while both VesperTurn's "still talking" output and the voice detector read quiet.

- words go **early**: at the first moment a send is possible, a small model judges whether the pause reads as unfinished. Unless it clearly does, the words are sent at once, since a send is never heard. `send_now=0` turns this off (fewer wasted calls, later sends);
- otherwise the **send** network decides. It is trained on the consequence: a send before a pause ends costs a wasted LLM call, a send after a real end costs the wait, at the price the preset asks for;
- the **commit** network is trained on ratings of how long a considerate listener would wait at each pause (a short wait after a finished sentence, a longer one after a half-said thought), and a commit during a pause the user then continues costs more where the rating says that wait was too early;
- a small **backstop** beside it estimates whether you are going to go on, and also commits when that chance is low enough. It mostly shortens the slowest waits;
- a pause that gets a send and then more speech is cancelled; if the words were already committed, `Cancel(committed=True)`.

The send timing assumes your reply starts about 0.7 s after a send. If yours differs, report it as you measure it: `stream.policy.report_startup(seconds)`.

| Preset | Characteristic |
|---|---|
| `instant` | Answers as soon as it can; the most wasted calls and cut-ins |
| `snappy` | Quick, with fewer cut-ins |
| `balanced` (default) | The general-purpose setting |
| `careful` | Waits longer on anything that might go on |
| `patient` | Waits the longest; hardly ever cuts in |

Measured on held-out sessions, on the cases of the figure at the top:

| Preset | Mid-thought pauses that got a send | Finished sentence: send, median | Reply, median | Reply, slowest 1 in 10 | Mid-thought pauses cut into | Extra LLM calls per turn end |
|---|---|---|---|---|---|---|
| `instant` | 21% | 0.33 s | 0.37 s | 0.91 s | 14% | 1.6 |
| `snappy` | 21% | 0.33 s | 0.41 s | 1.11 s | 8.2% | 1.6 |
| `balanced` (default) | 16% | 0.33 s | 0.83 s | 1.89 s | 3.0% | 1.2 |
| `careful` | 9.3% | 0.37 s | 1.19 s | 2.68 s | 1.0% | 0.8 |
| `patient` | 12% | 0.33 s | 1.73 s | over 3 s | 0.7% | 0.9 |

### Early sends

Sending the transcript to the LLM before the user has clearly finished, and withdrawing it if they carry on, is called speculative generation: Deepgram calls it [eager end of turn](https://developers.deepgram.com/docs/flux/voice-agent-eager-eot), and the incremental-dialogue literature calls it incremental processing ([Schlangen and Skantze, 2011](https://aclanthology.org/2011.dnd-2.11/); [Skantze, 2021](https://doi.org/10.1016/j.csl.2020.101178)). The saving is the LLM's time to first token, which would otherwise be added after the end of the turn: with `balanced` the words are at the LLM 0.33 s after you finish and the reply may be heard from 0.83 s, so the LLM has about half a second of head start. The cost is extra LLM calls, one for each early send that you then talk over (Deepgram quotes [50 to 70% more calls](https://developers.deepgram.com/docs/flux/voice-agent-eager-eot) for 100 to 200 ms).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/send_policy_dark.png">
  <img alt="Per preset and for silence timers: when the reply is sent and heard, extra LLM calls per turn end, and cut-ins" src="assets/send_policy_light.png">
</picture>

A silence timer sends and answers at the same moment, so it has no head start: the 0.3 s one wastes as many sends as `balanced` (1.3 against 1.2 per turn end) but answers at 0.3 s and cuts in on far more. The presets keep the early send and decide separately when the reply may be heard, which is what keeps cut-ins at 3% on `balanced` where a 0.7 s timer, at the same reply time, cuts in on 21%. Extra calls are not lower than a timer's at the same send time; they are the price of the head start, and `send_now=0` removes them (the words are then sent when the reply is). Systems that decide once, such as Smart Turn and VAP-2, make no early sends. Calls are counted as sends followed by more speech within 3 s, over 150 held-out finished sentences (166 turn ends).

Change preset at any time with `stream.policy.set_preset("patient")`. `price=`, `threshold=`, `reply_price=`, `reply_threshold=` and `send_now=` override single numbers of a preset (`rt.stream("balanced", threshold=0.4)`). A wasted send is a send the user then talked over: the turn is cancelled and sent again whole when they finish. If your LLM calls are cheap, take `snappy` or `instant`; if a talk-over is costly, take `careful` or `patient`.

## Hold or complete

If you want one decision, hold or complete, instead of a preset, open the stream with `policy="threshold"`:

<img src="assets/hold_or_complete_light.svg#gh-light-mode-only" alt="Hold or complete, as a sketch. The end-of-turn probability stays under the threshold during a mid-sentence pause, so the stream holds. After the sentence ends it crosses the threshold, and Send and Commit fire together." width="860">
<img src="assets/hold_or_complete_dark.svg#gh-dark-mode-only" alt="Hold or complete, as a sketch. The end-of-turn probability stays under the threshold during a mid-sentence pause, so the stream holds. After the sentence ends it crosses the threshold, and Send and Commit fire together." width="860">

```python
stream = rt.stream(policy="threshold")                     # eot_threshold=0.5
stream = rt.stream(policy="threshold", eot_threshold=0.7)  # waits for more certainty
```

The turn is complete at the first moment of silence where the end-of-turn probability, the number the TurnBench score ranks, reaches `eot_threshold`. There is no fixed wait: the first check is 0.16 s into a silence, it repeats every 20 ms while the stream holds, and 3 s of silence completes the turn regardless. `Send` and `Commit` come together, and a turn the user goes on after is cancelled as usual.

To make the decision yourself, read the probability directly: every stream, with a preset or a threshold, reports it each 20 ms as `stream.hazards[-1][0]`.

It is simpler than the presets, and much less careful. On the same cases as the preset table:

| Policy | Finished sentence: reply, median | slowest 1 in 10 | Mid-thought pauses cut into |
|---|---|---|---|
| `threshold`, 0.5 (default) | 0.33 s | 0.49 s | 26% |
| `threshold`, 0.6 | 0.33 s | 0.53 s | 21% |
| `threshold`, 0.7 | 0.33 s | 0.62 s | 18% |
| `balanced` preset, for comparison | 0.83 s | 1.89 s | 3.0% |

One probability cannot tell a slow but certain ending from an unfinished thought; the presets also read the kind of pause and the silence so far. Use it when you want a single, explainable switch; otherwise use a preset. On the command line: `python vesperasr.py models speech.wav --threshold 0.5`, or live with `python demo.py models --threshold 0.5`. In Pipecat: `VesperASRSTTService(rt, policy="threshold", eot_threshold=0.5)`.

## Use it in your own project

**A complete voice agent has four parts; VesperASR is the first.**

| Part | Who provides it | Notes |
|---|---|---|
| Listening: transcript, turn timing, barge-in, whispers | VesperASR | `push` the user's audio, read the events |
| LLM | You | Start it on `Transcript`, hold its output until `Commit`, drop it on `Cancel` |
| Streaming TTS | You | Feed it the LLM's output in sentence or clause chunks as it arrives, and be able to stop it at once on `Interrupt` and `Cancel` |
| Echo cancellation | You, recommended | Not required with headphones. With open speakers, cancel the agent's voice out of the microphone signal before you `push`: the runtime has none, so otherwise it hears the agent as the user and can cut the agent off or send its own words as a turn |

<img src="assets/one_turn_light.svg#gh-light-mode-only" alt="Two turns on one timeline. In the first, the user finishes a sentence: VesperASR emits a Word per word, then Send, which starts the LLM, and later Commit, when the reply is let through and the TTS speaks. In the second, the user adds more after the Send: Cancel drops that reply, and a later Send starts a new one." width="860">
<img src="assets/one_turn_dark.svg#gh-dark-mode-only" alt="Two turns on one timeline. In the first, the user finishes a sentence: VesperASR emits a Word per word, then Send, which starts the LLM, and later Commit, when the reply is let through and the TTS speaks. In the second, the user adds more after the Send: Cancel drops that reply, and a later Send starts a new one." width="860">

`example_agent.py` is a complete loop with a stand-in LLM and TTS (`python example_agent.py models`, or `--wav file.wav`): work starts at `Send`, the reply waits at a gate until `Commit`, a cancel before the commit is dropped silently, sentences stream to the TTS while the LLM writes, and history is trimmed to a token budget. Replace `llm_stream` and `speak` and the rest is the pipeline around them.

- **Call `push` on a steady cadence** and fast enough to keep up. Run it in a worker thread or process if your event loop must not block.
- **One `VesperASR` per process, one `Stream` per conversation.** Streams share one loaded `VesperASR`, run interleaved or from different threads, and give the same results as running alone. A stream's memory and the cost of a push stay flat however long it runs. Open a new one when the conversation changes.
- **Start your LLM on `Transcript`** (it follows its `Send` immediately), keep its output back until `Commit`, and drop the job on `Cancel`. On some turns the `Commit` arrives with the `Send`, so one loop covers both.
- **Say when your TTS plays.** Keep `stream.tts_playing` up to date; `Interrupt` and ducking depend on it.
- **Cancel echo before you push.** The runtime has no echo cancellation: with open speakers, use your transport's or device's, so the agent's voice is not heard as the user.
- **No LLM or TTS is included.** The stand-ins in `example_agent.py` only sleep.

### Pipecat

`vesperasr_pipecat.py` makes VesperASR a [Pipecat](https://github.com/pipecat-ai/pipecat) speech-to-text service that also decides the user's turn (tested with pipecat-ai 1.18):

```python
from vesperasr import VesperASR
from vesperasr_pipecat import VesperASRSTTService

rt = VesperASR("models")                 # once per process
stt = VesperASRSTTService(rt)            # once per call: preset=, policy="threshold", enable_eager_end_of_turn=True
pipeline = Pipeline([transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator])
```

The service recommends Pipecat's external turn strategies, so the user aggregator takes its turn decisions without a VAD-based turn stop or Smart Turn:

| VesperASR | Pipecat |
|---|---|
| The first word of a turn while the bot is quiet, or `Interrupt` while it speaks | The user's turn starts (and interrupts the bot) |
| `Word` | `InterimTranscriptionFrame` with the turn so far |
| `Commit` | The final `TranscriptionFrame`, then the user's turn ends. Its `result` is the `Transcript`, whisper reading included |
| `Send`, `Cancel` | With `enable_eager_end_of_turn=True`: an `EagerTranscriptionFrame` so the LLM starts early, and its withdrawal. Off by default: each withdrawn send costs an LLM call |
| A turn that ends while the bot speaks, with no `Interrupt` | Dropped if it reads as a backchannel ("mm-hm"); otherwise it starts the user's turn |

`punctuated=True` passes the punctuated words on (see Punctuation); turn decisions are the same either way. The bot's speaking state comes from Pipecat's bot speaking frames, so `tts_playing` needs no wiring. The input must be mono; Pipecat resamples it to 16 kHz.

**Install.** Pipecat needs onnxruntime 1.24.3 or later. On the CPU, `pip install -r requirements.txt pipecat-ai` is enough. On a GPU, Pipecat pulls in the CPU onnxruntime, which overwrites onnxruntime-gpu, so put a CUDA 12 build of onnxruntime-gpu back afterwards (1.24.4 to 1.26.0; 1.27 and later need CUDA 13, which the CUDA torch build does not ship):

```
pip install -r requirements-gpu.txt pipecat-ai
pip uninstall -y onnxruntime onnxruntime-gpu
pip install onnxruntime-gpu==1.26.0
```

pip may then warn that pipecat-ai wants `onnxruntime`: onnxruntime-gpu provides the same module. The tests in `test_pipecat.py` pass with onnxruntime-gpu 1.26.0 on the GPU and onnxruntime 1.32.0 on the CPU.

### Interruptions

While the agent is speaking, VesperTurn's interruption output decides whether to barge in. It is meant to stop the agent only when the user intends to cut in: a backchannel such as "mm-hm" or "yeah" should not (see the held-out numbers in [Results](#barge-in) for how often it is wrong). The runtime emits one `Interrupt` when that output is at or above 0.954 and the user has been voiced for 0.16 s (Silero). Stop your TTS on it. It also cancels the work started from the last send.

It needs to know the agent is speaking: set `stream.tts_playing = True` while your TTS plays and `False` when it ends. When the agent is silent there is no `Interrupt`; the user talking is a normal turn.

### Ducking

Optional, off by default. Pass `duck=True` and the stream also tells you when to lower your agent's volume and when to bring it back, so a cough or a "mhm" does not cut the agent off or leave it quiet:

```python
stream = rt.stream("balanced", duck=True)

stream.tts_playing = tts.playing
for ev in stream.push(block):
    if isinstance(ev, Duck):        tts.volume = 0.25     # the user made a sound over the agent
    elif isinstance(ev, Unduck):    tts.volume = 1.0      # nothing came of it: back up
    elif isinstance(ev, Interrupt): tts.stop()            # a real barge-in
```

`Duck` fires after 0.06 s of the user's voice while the agent speaks (`duck_after`). Then one of three things follows: `Interrupt` (stop the TTS; there is no `Unduck`), `Unduck` once the user has been silent for 0.4 s (`duck_release`), or `Unduck` because the agent stopped speaking. It uses the same "agent is speaking" input as `Interrupt` and does nothing when the agent is silent. You apply the volume change; the runtime only says when.

### Whispers

A user who whispers usually has a reason: a child has just fallen asleep, someone else is in the room, or it is late. Sometimes the volume was simply left too high, and a whisper is the quickest way to ask for a quieter reply. An agent that answers at full volume ignores that, and a blaring reply can be jarring. Amazon Alexa's Whisper Mode, which answers a whisper with a whisper, is one example. VesperASR gives you the signal and leaves the response to you: speak quietly, lower the volume, hold back a notification, log it. It is optional metadata and never changes when a turn is sent. The head was trained on whispered and normal speech in ten languages (German, English, Spanish, French, Italian, Japanese, Korean, Portuguese, Russian, Chinese). Every `Transcript` carries it at three levels of detail, so take the one your pipeline wants:

| You want | Read | You get |
|---|---|---|
| One flag for the whole turn | `ev.whisper` | `label` (`"whispered"` or `"normal"`), `whispered_share` (0 to 1), `whisper_score`, `n_words` |
| Stable runs, no flicker (captions, voice mirroring) | `ev.segments` | a list of runs, each with `label`, `start`, `end`, `text`, `whisper_score` |
| Every word, your own smoothing | `[w.whisper for w in ev.words]` | a score per word, 0 normal to 1 whispered |

```python
from vesper_vocalization import to_dict

if isinstance(ev, Transcript):
    meta = {"whisper": to_dict(ev.whisper)}                 # or to_dict(ev.segments) for the runs
    # {"whisper": {"label": "normal", "whispered_share": 0.0, "whisper_score": 0.006, "n_words": 7}}
    job = start_llm(ev.text, meta)                          # your pipeline decides what to do with it
```

Segments are the default choice: a run counts as whispered only when it is sustained, so one noisy word does not flip it. Word scores are the raw reading and jitter on short words.

**Leaving it out.** `VesperASR("models", vocalization=False)` neither loads nor runs the whisper head, and `vespervocalization_int8.pt` is then not needed. `Transcript.whisper` is `None`, `Transcript.segments` is empty and `Word.whisper` is 0, so code that reads them (like the examples here) needs a check. Words, sends and every other output are unchanged.

## Input handling and edge cases

`stream.push` accepts what real audio pipelines produce, so you do not need defensive code around it:

float32 or float64 in -1 to 1 or int16 PCM, any block length (even one sample), `(n, 1)` arrays and empty blocks are accepted; NaN or inf samples count as silence. Stereo or another type raises `ValueError`/`TypeError` with the fix in the message, `push` after `finish()` raises `RuntimeError` (open a new `Stream`), and a second `finish()` returns `[]`.

A wrong sample rate cannot be detected: resample to 16 kHz mono first. A missing release file raises `FileNotFoundError` naming the file; `device="cuda"` without a CUDA `torch`, or with an encoder that cannot use the GPU, raises `RuntimeError`; files from mixed releases give a `RuntimeWarning`. The runtime loads with `warmup=True` (about a second), which moves one-time CUDA and ONNX initialisation out of your first real chunk (on a GPU the worst first-chunk stall drops from about 440 ms to about 150 ms).

## Speed and devices

`VesperASR(models, device="auto" | "cpu" | "cuda", threads=None, memory_pool=True)`: `"cpu"` runs everything on the CPU, `"cuda"` runs the turn head and the encoder on the GPU and raises if the encoder cannot, `"auto"` (default) uses the GPU when it can and otherwise falls back with a warning that says why. The command line, `demo.py` and `example_agent.py` take `--gpu` and `--cpu`.

`python bench.py models speech.wav --gpu|--cpu` measures push time, tail-decode time and real-time factor on your machine.

| Device | Real-time factor | Push (280 ms block), median / p99 | Tail decode for a send | `finish()` |
|---|---|---|---|---|
| Intel i7-12700F, 6 threads | 0.32x (3.1x faster than real time) | 71 ms / 590 ms | 57 ms | 59 ms |
| NVIDIA RTX 5070 | 0.09x (11x faster than real time) | 20 ms / 160 ms | 13 ms | 65 ms |

Measured with `bench.py` on 60 s of a recorded call, pushed in 280 ms blocks. On the CPU 1.9% of blocks took longer than the audio they carried, none on the GPU; a live loop that pushes blocks from a thread absorbs those. Short looks at the unfinished recognizer chunk cost extra encoder passes.

- **GPU install:** `requirements-gpu.txt` pins a CUDA `torch` and `onnxruntime-gpu` (CUDA 12, cuDNN 9). `onnxruntime-gpu` replaces `onnxruntime`, so use a fresh environment or uninstall that first. If you create your own ONNX Runtime sessions, import `torch` first so the CUDA libraries are found. `rt.info` reports where each part runs.
- **CPU threads:** the default is a third of the cores, at most 6; set `threads=` to override.
- **GPU graphs:** on a CUDA device the turn head and the main encoder pass run as recorded CUDA graphs, which is most of the GPU speed. Where one cannot be used, that part runs the ordinary way; `VESPER_NO_GRAPH=1` turns them off.
- **Memory:** about 1.8 GB of RAM on a CPU and 4.2 GB on a GPU at peak, and about 2.8 GB of GPU memory. A stream's own memory stays flat however long it runs: the per-frame outputs (`risk`, `why`, `hazards`, `acts`) keep the last 30 s (`rt.stream(history_s=60)` changes it, `None` keeps everything), with absolute frame indices.
- **Block size matters:** push audio in blocks of about 280 ms, as `demo.py` and `example_agent.py` do. 20 ms pushes run much slower (about 1.2x real time on the RTX 5070, below real time on the CPU).
- **Standby:** `rt.stream(standby=4.0)` (the default) puts the ASR to sleep after 4 s without sound (the voice detector or an energy rise over the noise floor, so whispers count). Silent chunks then cost no encoder or decoder pass and the turn head idles; a 65 s clip with a 25 s silent gap ran in about half the time. `standby=None` turns it off.
- **Fast ASR-ready path:** `rt.stream(fast=True)` is the default. It lets a send go out sooner by decoding the still-filling encoder chunk (see [How it works](#how-it-works)). `fast_margin=0.16` trades 140 ms for a more accurate last word; `fast=False` waits for the chunk to close.

## Reading every output

**VesperTurn** (per 20 ms frame):

| Output | How to read it |
|---|---|
| Doubt | `stream.risk[-1]`: how far the commit rule is from firing (1 while the user speaks and in the first 0.16 s of a pause, falling towards 0 as the reply gets closer; with `policy="threshold"`, 1 minus the end-of-turn probability) |
| Hazards | `stream.hazards`, per frame, about the user: column 0 end-of-turn probability, column 2 the barge-in output `Interrupt` reads, column 3 take-over (the share of the floor the user is expected to hold 0.7 to 2.4 s ahead, 0 to 1: the better score for ranking interruptions, see [Results](#dev-set-benchmark); barge-in does not read it). Column 1 is zero |
| Dialogue act | `stream.act(frame=-1, speaker=0, at="end")` returns `{turn, backchannel, floor_take, no_floor_take}`; `Send.act` is the reading at the send. It is informational and never changes a send. A backchannel is speech that holds no meaning for the conversation, is not acknowledged and does not change its course; it can be one sound or a full sentence |
| Pause reading | `stream.why[-1]`: probabilities of finished / finished then added more / mid-thought / trailed off; `Send.why` and `Commit.why` carry the reading at the event |
| Policy | `stream.policy`: `preset`, `price`, `threshold`, `reply_price`, `reply_threshold`, `set_preset(name)` (with `policy="threshold"`: `eot_threshold`); `stream.acts` holds the dialogue-act history |

**VesperVocalization head**: `Word.whisper` is 0 (normal) to 1 (whispered); `Transcript.segments` are runs of words with a label; `Transcript.whisper` carries `label`, `whispered_share`, `whisper_score`, `n_words`. `VocalizationReader.frame_scores(tap9_features)` gives per-frame scores.

**ASR and voice activity**: `stream.open_word` is the word still being spelled out; `stream.vad_prob` is `(Silero probability of the user channel, stream time)`.

## How it works

<img src="assets/how_it_works_light.svg#gh-light-mode-only" alt="How VesperASR works. Your audio goes to a Silero voice detector and to a frozen Nemotron streaming speech recognizer, which writes the transcript. Two small heads read the recognizer's inner layers: VesperTurn (are you still talking, is the thought finished, what kind of pause is it and how long would a person wait, and while the agent talks, do you intend to cut in rather than just backchannel) and optional VesperVocalization (whispered or not). A send policy makes two decisions per pause: Send, which gives your words to the LLM at the earliest sensible moment, and Commit, which starts the reply a little later; a send is cancelled if you go on." width="860">
<img src="assets/how_it_works_dark.svg#gh-dark-mode-only" alt="How VesperASR works. Your audio goes to a Silero voice detector and to a frozen Nemotron streaming speech recognizer, which writes the transcript. Two small heads read the recognizer's inner layers: VesperTurn (are you still talking, is the thought finished, what kind of pause is it and how long would a person wait, and while the agent talks, do you intend to cut in rather than just backchannel) and optional VesperVocalization (whispered or not). A send policy makes two decisions per pause: Send, which gives your words to the LLM at the earliest sensible moment, and Commit, which starts the reply a little later; a send is cancelled if you go on." width="860">

All of it is one `push(audio)` call. You bring the LLM and the voice.

| Component | Output | Parameters |
|---|---|---|
| Nemotron streaming ASR (frozen) | Transcript as normal, word timing, encoder features | 637,997,356 |
| **VesperTurn** | Per 20 ms frame: end and interruption outputs, pause kind, how long a person would wait, who holds the floor next, whether the user is still talking | 19,727,289 |
| **Send policy** | Send and commit decisions, per preset | 57,902 |
| **VesperVocalization head** | Whispered or normal, per word | 2,163 |
| **Total** | | 657,784,710 |

**Inputs per 20 ms frame.** Mel features, Silero voice activity, voice-activity geometry features, and the encoder taps. The taps are PCA int8 codes of the latest complete 560 ms encoder chunk and of short looks into the chunk still filling (every 160 ms, near speech onsets and pauses), so the head reads only what a live system already has. The second voice-activity slot is for your agent: the runtime sets it from `stream.tts_playing`, never from audio, and the microphone signal must not contain the agent's voice.

**VesperTurn** is one network over the frozen encoder features, trained on the outcome of recorded conversations: what happened after each pause, what kind of pause it was, how long a considerate listener would wait, who spoke next, and whether the user was still speaking. Every output uses only audio that has already arrived. At the end of a stream the runtime also sends the turn in progress if the user was voiced for at least 160 ms in the last 3 s.

**Send policy.** A small send network per preset, and a commit network and backstop shared by all presets, read VesperTurn's outputs and the silence so far (see [Choosing a preset](#choosing-a-preset)). The send also needs the recognizer, see ASR ready.

**ASR ready.** A send needs every word the user said. The runtime treats the ASR as ready once an encoder chunk that ends at least 0.16 s after the user's last voiced frame has been released. With `fast=True` (the default) it does not wait for the chunk to close: once the send policy would otherwise fire, it encodes the still-filling chunk from what has arrived (padded to the encoder's 80 ms stride by repeating the last frame, committed state untouched), decodes the tail from a copy of the decoder state, and counts the ASR as ready when that probe has seen audio `fast_margin` (default 0) seconds past the last voiced frame. `fast_margin=0.16` trades 140 ms for a more accurate last word.

**VesperVocalization head** pools an encoder-layer-9 whisper score over each word's frames with attention. A run of words is labelled whispered when its mean logit clears a length-dependent bar. It never affects a send.

## Results

### Send policy

Measured on held-out sessions (OtoSpeech and Open Yap) with the int8 models; the presets were fitted on one half of them and every number is from the other. Each preset starts talking sooner than its 1.0.2 namesake on median and average (the slowest waits of `balanced` and `careful` are a little longer) and cuts in slightly more often (0.2 to 1.2 points). It sends much earlier, a median 0.33 to 0.37 s after a finished sentence against 0.43 to 1.27 s, at the price of more wasted sends: 9 to 21% of mid-thought pauses against 2 to 14%. `send_now=0` brings that back to the 1.0.2 level. The preset table is under [Choosing a preset](#choosing-a-preset), the comparison with other systems at the top.

The labels behind the wait targets come from language models, the held-out audio is two-party English conversation, and the policy design and the level of the early send were set with the evaluation half in view.

**Languages.** The turn heads were trained and tested on English conversation; the recognizer is Nemotron's, with its other languages (`lang="auto"`). Turn timing is broadly similar across languages ([Stivers et al., 2009](https://doi.org/10.1073/pnas.0903616106)) and the recognizer's features are not specific to English, so other languages, especially ones close to English, may work. We have not tested that, and tonal languages may be harder.

### TurnBench v2 leaderboard

Our first entry, VesperASR-0.7B-EOU (model files 1.0.1, not the current model), on the [TurnBench v2](https://turnbench.sesame.com) hidden test set, scored by the TurnBench team at our declared thresholds. Rank is by AUC at +200 ms. On 8 December 2026 it was 3rd (end of turn) and 4th (interruption) of 13 entries. At the latest check, 14 December 2026, newer entries from others had moved it to 5th and 6th of 15.

| Task | Rank, 8 Dec 2026 | AUC +0 ms | **AUC +200 ms** | AUC +500 ms | Balanced accuracy at +200 ms |
|---|---|---|---|---|---|
| End of turn | **3rd of 13** | 0.781 | **0.823** | 0.840 | 0.749 |
| Interruption | **4th of 13** | 0.597 | **0.801** | 0.892 | 0.738 |

The current model (files 1.0.2) has not been scored on the test set. How its files are made, and what it hears, is in [TURNBENCH.md](TURNBENCH.md).

### Dev-set benchmark

TurnBench v2 development set, scored with its own AUC at +200 ms. No weights were fitted on it; the checkpoint (the new model, files 1.0.2), thresholds and readouts were chosen on it, so read these as optimistic.

| Task | Other speaker's channel heard (benchmark condition) | Other channel empty (user audio only) |
|---|---|---|
| End of turn | 0.864 | 0.844 |
| Interruption | 0.832 | 0.814 |

Both columns use the interruption readout of [TURNBENCH.md](TURNBENCH.md), which the runtime's barge-in does not use; only the first includes the combiner.

**Live, user audio only.** The new VesperASR runtime (release 1.0.3, files 1.0.2) streaming each dev speaker, with its own choice of looks (end of turn: `hazards` column 0, interruption: column 3), next to other systems that hear one speaker:

<img src="assets/live_user_only_light.svg#gh-light-mode-only" alt="AUC at +200 ms hearing the user only. End of turn: VesperASR 0.837, VAP-2 0.831, Srota-Turn 0.822, Smart Turn 0.623. Interruption: VesperASR 0.807, VAP-2 0.798, Srota-Turn 0.772." width="860">
<img src="assets/live_user_only_dark.svg#gh-dark-mode-only" alt="AUC at +200 ms hearing the user only. End of turn: VesperASR 0.837, VAP-2 0.831, Srota-Turn 0.822, Smart Turn 0.623. Interruption: VesperASR 0.807, VAP-2 0.798, Srota-Turn 0.772." width="860">

| AUC | End of turn +200 ms | +500 ms | Interruption +200 ms | +500 ms |
|---|---|---|---|---|
| **VesperASR (1.0.3)** | **0.837** | **0.848** | **0.807** | **0.896** |
| VAP-2, other channel silent | 0.831 | 0.829 | 0.798 | 0.873 |
| Srota-Turn, no partner | 0.822 | 0.832 | 0.772 | 0.848 |
| Smart Turn v3.2, at 0.2 s of silence | 0.623 | 0.725 | | |

The new model's leads over VAP-2 are small: 0.007 and 0.009 at +200 ms, 0.019 and 0.023 at +500 ms. Resampling the 38 conversations 2,000 times, it stays ahead in 69% and 68% of resamples at +200 ms (end of turn, interruption) and in 78% and 96% at +500 ms. Consistent, but small; the interruption lead at +500 ms is the clearest. `turnbench_live.py` recreates these files.

### Barge-in

Interruption stops on held-out overlaps (stop at the first frame with the output over the threshold, user voiced 0.16 s): the threshold 0.954 stops talking wrongly on 0.9% of overlaps that were not take-overs while catching 40% of real take-overs within 1.5 s, median 0.38 s after the onset (1.0.2 model, same overlaps: 0.8%, 38%, 0.44 s).

## Precision

VesperTurn and VesperVocalization are W8A8 quantization-aware trained and ship as int8; the send policy is fp32 (57,902 parameters, CPU). The backbone is the Nemotron streaming encoder in a mixed int8/fp16-weight ONNX export with fp32 arithmetic. The encoder-feature projection is `assets/nem_taps.npz`.

## Training data

**No training data or datasets are included in this release.** It consists of code, model weights and runtime assets only. The corpora and models named below are available from their respective providers under their own terms (see [Licences](#licences)).

| Corpus | Role |
|---|---|
| OtoSpeech full-duplex 280h | Training and validation |
| Open Yap 1k | Training and validation |

Both are licensed for commercial use, and the turn labels are our own.

Sessions were split into training, held-out and validation sets by session. The numbers above are on held-out sessions. VesperTurn was trained on sessions encoded with the int8 backbone, following a teacher that also heard the other speaker where the teacher was closer to the label, with quantization-aware steps included. The send policy was trained on the same encoded sessions.

**Training labels.** Turn labels come from [Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it) (QAT w4a16 build, served with vLLM), which rated segments from OtoSpeech and Open Yap as one of four moves: Turn, Backchannel, floor-taking interruption or non-floor-taking interruption. A classifier trained on those ratings extended them to the remaining voice-activity segments. Resume-risk targets come from the future voice activity of the same conversation.

**Turn-model targets.** VesperTurn learned from what happened after each pause (did the speaker go on, did the other take the floor), pause explanations labelled by Qwen from the words and the later audio, and ideal-wait ratings: [Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it) rated how long a considerate listener would wait at each ending, and two cross-fitted [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) adapters reproduced those ratings for every pause. A third Qwen2.5-0.5B-Instruct adapter, distilled from Gemma's ratings, scores how likely the sentence was finished at the last word before each pause; VesperTurn learns that score as an auxiliary target, never as an input. These text models are used for training only.

**Whisper data.** The VesperVocalization head is trained on Qwen3-TTS whisper speech against TTS normal speech, in ten languages.

## Files

| File | Contents |
|---|---|
| `vesperasr.py` | Runtime: front-end, ONNX encoder and decoder, VesperTurn, VesperVocalization, `Stream` events and a command line |
| `vesper_send_policy.py` | The send policy and presets, and the hold-or-complete threshold policy |
| `vesper_turn.py` | VesperTurn, which also reads short looks at the unfinished recognizer chunk; on a GPU its steps are recorded as CUDA graphs |
| `vesper_graph_encoder.py` | The GPU encoder path: one 560 ms chunk per CUDA graph, with the plain encoder as the fallback |
| `make_cpu_encoder.py` | Writes `encoder_taps_cpu.onnx` from the encoder (needs the `onnx` package; the release already contains the file) |
| `make_gpu_encoder.py` | Writes `encoder_taps_gpu.onnx` from the encoder (needs the `onnx` package; the release already contains the file) |
| `vesper_hist.py` | Bounded histories that keep a long stream's memory flat |
| `vesper_vocalization.py` | Whisper reader: word, segment and utterance views |
| `vesperasr_pipecat.py` | Pipecat speech-to-text service with VesperASR's turn decisions (needs `pipecat-ai`) |
| `example_agent.py` | A voice-agent loop with a stand-in LLM and TTS: gated output, silent drops, streaming sentences, history budget (`--cpu` or `--gpu`) |
| `demo.py` | Live demo: microphone or recording through the whole runtime (`--cpu` or `--gpu`) |
| `test_policy.py`, `test_runtime.py`, `test_pipecat.py` | Policy, runtime and Pipecat tests (the runtime tests need the release files, the Pipecat tests `pipecat-ai`) |
| `bench.py` | Speed check of this machine (`--cpu` or `--gpu`) |
| `requirements.txt`, `requirements-gpu.txt` | Python dependencies for the CPU and the GPU install |
| `pyproject.toml`, `PYPI.md` | Makes the repository pip-installable (`vesperasr-models` and `vesperasr-demo` commands); `PYPI.md` is the short description shown on PyPI |
| `assets/manifest.json` | Components, parameter counts, licences, training-data statement, model file sizes and checksums |
| `get_models.py` | Downloads the model files from the release and verifies them |
| `turnbench_run.py` | Makes the TurnBench dev files from the new model, files 1.0.2 ([how](TURNBENCH.md#reproducing-the-dev-files)) |
| `turnbench_combiner.py`, `.json` | The last scoring step of the benchmark entry; the runtime does not run it |
| `TURNBENCH.md` | Write-up of the TurnBench v2 entry: model, inputs, thresholds and the causality test |
| `LICENSE`, `LICENSE-OpenMDW-1.1`, `NOTICE`, `CITATION.cff` | Our MIT licence, NVIDIA's OpenMDW-1.1 licence for the backbone files, third-party notices, citation details |
| `assets/` | Silero VAD (ONNX), mel filterbanks, token list, encoder-feature projection, figures |

## Contact

Email [Xsysrith@gmail.com](mailto:Xsysrith@gmail.com), or join [Xsysrith Dev on Discord](https://discord.gg/g3FhBJSSV3). Bugs and feature requests: [GitHub Issues](https://github.com/Xsysrith/VesperASR/issues).

## Licences

**This project.** The code, the two heads (VesperTurn and VesperVocalization) and the send policy are released under the [MIT License](LICENSE), copyright (c) 2026 Xhaiden Anderson (Xsysrith). You may use, change and ship them in commercial and closed-source products. Keep the copyright line and licence text with copies. A mention or citation (see `CITATION.cff`) is appreciated but not required. [`NOTICE`](NOTICE) lists the third-party files below and the notices that go with them.

**Backbone.** [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) is released under [OpenMDW-1.1](https://openmdw.ai/license/1-1/), included here as [LICENSE-OpenMDW-1.1](LICENSE-OpenMDW-1.1). Its terms apply to the backbone files and to anything redistributing them.

**Shipped third-party file.** `assets/silero_vad_16k_op15.onnx` is the [Silero VAD](https://github.com/snakers4/silero-vad) (MIT), the voice detector the heads read.

NVIDIA and Nemotron are trademarks of NVIDIA Corporation. VesperASR is built on NVIDIA's openly licensed Nemotron model and is not affiliated with or endorsed by NVIDIA.

Amazon Alexa, named in [Whispers](#whispers) as an example of a whisper-aware assistant, is a trademark of Amazon.com, Inc. or its affiliates. VesperASR is not affiliated with or endorsed by Amazon.

**Data and models used for training.** Neither these datasets nor the weights of these models are included in this release.

| Resource | Use here | Terms |
|---|---|---|
| [OtoSpeech full-duplex 280h](https://huggingface.co/datasets/otoearth/otoSpeech-full-duplex-280h) | Training audio | CC BY 4.0 |
| [Open Yap 1k](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k) | Training audio | Open Yap 1K Data Use Agreement (research and commercial use) |
| [Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it) | Rated the segments the turn labels come from, and the pauses behind the completeness target | Apache 2.0 |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Adapter-tuned graders that reproduce Gemma's ideal-wait ratings for VesperTurn's reply targets, and a completeness scorer (auxiliary training target) | Apache 2.0 |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | Synthetic whispered and normal speech for the VesperVocalization head | Apache 2.0 |
