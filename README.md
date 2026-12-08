<div align="center">

<h1>VesperASR</h1>

<h3>The listening half of a voice agent, handled in one runtime.</h3>

<p>Streaming transcription, turn timing, barge-in and whisper detection.<br>Your audio in, events out: bring your own LLM and TTS.</p>

<img alt="release v1.0.1" src="https://img.shields.io/badge/release-v1.0.1-2f6feb"> <a href="#turnbench-v2-leaderboard"><img alt="TurnBench v2, 8 December 2026: 3rd of 13 end of turn, 4th of 13 interruption" src="https://img.shields.io/badge/TurnBench%20v2%2C%20Dec%202026-%233%20end%20of%20turn%20%C2%B7%20%234%20interruption-2f6feb"></a> <img alt="python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab"> <a href="#licences"><img alt="licence: MIT code, OpenMDW-1.1 backbone" src="https://img.shields.io/badge/licence-MIT%20code%20%C2%B7%20OpenMDW--1.1%20backbone-555555"></a> <img alt="runs on CPU and NVIDIA GPU" src="https://img.shields.io/badge/runs%20on-CPU%20%C2%B7%20NVIDIA%20GPU-555555"> <img alt="user audio only" src="https://img.shields.io/badge/input-user%20audio%20only-555555"> <img alt="int8 heads" src="https://img.shields.io/badge/heads-int8-555555"> <a href="https://huggingface.co/Xsysrith/VesperASR"><img alt="Hugging Face: Xsysrith/VesperASR" src="https://img.shields.io/badge/Hugging%20Face-Xsysrith%2FVesperASR-ffd21e"></a> <a href="https://discord.gg/g3FhBJSSV3"><img alt="Discord: Xsysrith Dev" src="assets/discord_badge.svg"></a>

<p><a href="#install">Install</a> · <a href="#quick-start">Quick start</a> · <a href="#demo">Demo</a> · <a href="#choosing-a-preset">Presets</a> · <a href="#pipecat">Pipecat</a> · <a href="#whispers">Whispers</a> · <a href="#what-we-think-good-turn-detection-is">Our take</a> · <a href="#how-it-works">How it works</a> · <a href="#results">Results</a> · <a href="https://github.com/Xsysrith/VesperASR/releases">Releases</a></p>

<a href="https://www.youtube.com/watch?v=iAGSRQjhzHE"><img alt="Watch the 45-second demo on YouTube: a silence timer cuts in on a mid-thought pause, VesperASR waits and replies when you have finished." src="assets/demo_video.png" width="640"></a>

</div>

**A streaming speech recognizer that tells your voice agent when to answer.** One `push` call handles voice activity, transcription, turn ends and barge-ins, and even tells you when the user is whispering. Add your LLM and streaming TTS and you have a voice agent: no fixed silence timer, nothing to stitch together. No stack of separate models: one recognizer and a few small heads.

**Model:** VesperASR-0.7B-EOU, 0.74B parameters in all: [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (frozen, 638M) plus 98M of VesperASR heads. EOU stands for end of utterance.


<img alt="VesperASR model card. Quick when you have finished, patient when you haven't: no set wait, it decides each time from what you said and how you said it. After a finished sentence, words sent to the LLM before the real person started speaking: balanced 76%, re-tuned Smart Turn 42%, 0.7 s silence timer 64%. Leaves you waiting (finished, no reply 2 s later): balanced 7.5%, re-tuned Smart Turn 39%, 0.7 s silence timer 1.5%. Starts talking on a mid-thought pause: balanced 2.2%, re-tuned Smart Turn 1.8%, 0.7 s silence timer 21%. 3.6x faster than real time on an Intel i7-12700F CPU, 12.5x on an NVIDIA RTX 5070 GPU. Full table below." src="assets/send_policy_light.png#gh-light-mode-only">
<img alt="VesperASR model card. Quick when you have finished, patient when you haven't: no set wait, it decides each time from what you said and how you said it. After a finished sentence, words sent to the LLM before the real person started speaking: balanced 76%, re-tuned Smart Turn 42%, 0.7 s silence timer 64%. Leaves you waiting (finished, no reply 2 s later): balanced 7.5%, re-tuned Smart Turn 39%, 0.7 s silence timer 1.5%. Starts talking on a mid-thought pause: balanced 2.2%, re-tuned Smart Turn 1.8%, 0.7 s silence timer 21%. 3.6x faster than real time on an Intel i7-12700F CPU, 12.5x on an NVIDIA RTX 5070 GPU. Full table below." src="assets/send_policy_dark.png#gh-dark-mode-only">

<details>
<summary>The figure above as text</summary>

Quick when you have finished, patient when you haven't: transcript, turn end, barge-in and whispers in one pass.

| System | Test 1, finished sentence: sent before the person spoke (of 749) | Typical send (median) | Middle half | Left waiting: no reply by 2 s | No reply by 3 s | Test 2, mid-thought pause: starts talking (of 600) |
|---|---|---|---|---|---|---|
| A real person (reference, voice starts) | - | 1.15 s | 0.70 to 1.74 s | - | none (by selection) | not measured |
| VesperASR, instant | 85% | 0.36 s | 0.30 s to 0.48 s | 1.6% | 0.8% | 11% |
| VesperASR, snappy | 79% | 0.42 s | 0.32 s to 0.98 s | 2.3% | 0.8% | 6.2% |
| VesperASR, balanced (default) | 76% | 0.46 s | 0.32 s to 1.02 s | 7.5% | 2.1% | 2.2% |
| VesperASR, careful | 69% | 0.82 s | 0.40 s to 1.22 s | 23% | 6.5% | 0.8% |
| VesperASR, patient | 52% | 1.20 s | 0.56 s to 1.62 s | 50% | 16% | 0.2% |
| Smart Turn v3.2, default settings | 41% | over 3 s | 0.37 s to 3.00 s | 55% | 55% | 5.0% |
| Smart Turn v3.2, re-tuned | 42% | 0.90 s | 0.80 s to 2.66 s | 39% | 7.2% | 1.8% |
| fixed silence timer (Silero VAD), 0.1 s | 94% | 0.26 s | 0.19 s to 0.32 s | 0.1% | 0.0% | 83% |
| fixed silence timer (Silero VAD), 0.7 s | 64% | 0.83 s | 0.80 s to 0.90 s | 1.5% | 0.7% | 21% |
| fixed silence timer (Silero VAD), 2 s | 14% | 2.14 s | 2.11 s to 2.21 s | 99% | 6.0% | 0.3% |

The point: there is no set wait; VesperASR decides each time from what you said and how you said it. Balanced sends a finished sentence to the LLM a median 0.46 s after the last word, and starts talking on a mid-thought pause 2.2% of the time, against 21% for a 0.7 s timer.

How to read it: a system's time is when your words go to the LLM, which still has to produce an answer and a voice; a person's time is when their voice starts. For VesperASR, Test 1 is the **send** (a send inside a pause is cancelled if the person goes on) and Test 2 counts the **commit**, the moment it would start talking. The other systems decide once, so their send is their reply. Half of the real people started 0.7 to 1.7 s after the last word. A person had already judged you finished before they spoke, so that is the latest a send should go out, not a target.

Cases: held-out two-person English conversations; every system hears only the user. Finished: a complete sentence the partner answered within 3 s. Pause: 0.5 to 3 s of silence after unfinished words, after which the speaker carried on. Time runs from the end of the last word; no reply by 3 s counts as 3 s in the medians. Re-tuned: settings picked on other held-out sessions. VesperASR is the real runtime replayed over the audio, with a measured 16 ms of compute added to every send. Smart Turn is asked once per pause: "done" sends after a short wait, "not done" waits out its 3 s timeout (2.5 s re-tuned).

Development-set benchmark (TurnBench v2 dev, AUC at +200 ms): 0.815 end of turn, 0.738 interruption (0.807 with the benchmark readout), see [Results](#dev-set-benchmark) and the [write-up](TURNBENCH.md).

</details>

## What we think good turn detection is

**The goal.** The fastest reply that is least likely to cut you off, judged for each moment. The wait is not one fixed time and not a yes or no: it depends on what was said, how it was said and how the turn has gone so far. After a clearly finished sentence, reply almost at once. After an unfinished one, wait longer. For someone who keeps losing their thread, wait a little longer even on a sentence that sounds complete, though not for long. Faster is usually better, but only as far as it stays polite. Do not waste LLM and TTS calls on guesses that get dropped.

**Why not just forecast who speaks next?** A forecast learns what people did: an average over everyone, hesitations, distraction and each moment's own motives included. That is a different question from the shortest wait a considerate listener would take, one that neither leaves you hanging nor cuts you off and reads as judgement. Acted on directly, it errs towards waiting: in an early test on our held-out conversations, replying once the forecast risk was low enough caught much of when people were done but waited long on turn ends it was unsure about (about 1.6 s on average at a 10% cut-in rate, the slowest tenth held at the 3 s cap).

**So the wait has to be shaped.** The forecast is an input. The target is the shortest wait a respectful listener would take. We start from the real outcome of each pause in recorded conversations, then nudge the wait using a language model's judgement of whether a considerate listener would have waited less or more at that pause. That is a design choice, not a measured human preference, and it matters as much as the aim.

**Why there are presets.** The figure above is an offline replay of two-person English conversations, so it cannot show how a live listener reacts to a different reply time. Your voice, your LLM's speed and your users all change what feels right: try the presets (see [Choosing a preset](#choosing-a-preset)) and keep the one that feels most natural.

**What a real pipeline has.** The user's audio, the transcript and when its own voice is playing. There is no human on a second channel: the other party is a synthetic voice with different intonation, latency and intent, and its start is the agent's own decision.

**Where TurnBench v2 agrees.** It scores causal per-frame probabilities at hidden decision points that treat positives and negatives alike, which fixes v1, where simple voice-activity rules could rank near the top.

**Where it doesn't.** It measures one decision, 200 ms after a pause, with AUC and balanced accuracy, and does not score how long an agent waits, patience on unfinished thoughts or wasted calls. It lets entries read both speakers' channels; its own notes say "in deployment that channel is the agent itself". On dev, how long speech goes on after the onset predicts its interruption labels better than our output does (0.802 with a readout that adds our user-is-speaking-now output, against 0.727; see [Results](#dev-set-benchmark)). That is odd, since our output was trained on labels an LLM gave from context and from the effect on the conversation. It may come from the benchmark's labelling style or its mix of recordings; we have not tested which. So we report it as a measure of one skill and do not tune for it.

## Why use it

| | A silence timer or VAD endpointer | VesperASR |
|---|---|---|
| **When it answers** | After a fixed quiet period, the same for "my number is five five five..." and "thanks, that's all" | Per frame, from what was said and how it sounded: a finished sentence is sent a median 0.36 s after the last word on `instant`, 0.46 s on `balanced` (test 1 above) |
| **Wrong guesses** | Cut people off, or wait too long to be safe | A premature send is cancelled and resent whole, and the reply is held back until the commit; you pick the trade with one preset |
| **Barge-in** | Separate model, or guess from VAD | The same pass: `Interrupt` fires while the agent speaks, for a real interruption and not for a backchannel. Optional `Duck` / `Unduck` events lower and restore your TTS volume meanwhile |
| **Whispers** | Not available | Each word carries a whisper score and the transcript has whisper segments |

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

Python 3.10 or newer. The model files are on the Releases page and on [Hugging Face](https://huggingface.co/Xsysrith/VesperASR) (`get_models.py` fetches them from the release; `--cpu` skips the GPU-only encoder file, `--no-whisper` the optional whisper head); this repository holds the code, the Silero voice detector and the front-end assets. Keep all model files from the same release together: the runtime warns if their versions differ. The `.pt` files are PyTorch pickles, so load only files from the official release; `get_models.py` checks their SHA-256 sums.

| Release file | What it is |
|---|---|
| `encoder_taps_mixed_int8_fp16w.onnx` and `.data` | Nemotron streaming encoder, int8 with fp16 weights, with the tap outputs the heads read |
| `encoder_taps_gpu.onnx` | Used on a GPU, ignored on a CPU: the same encoder graph rewritten (`make_gpu_encoder.py` regenerates it; needs the `onnx` package) so one 560 ms chunk runs as a single CUDA graph. It reads the weights of the file above, so keep the two in the same folder. If it is missing or fails its start-up check, the plain GPU encoder runs. `VESPER_NO_GRAPH=1` turns all CUDA graphs off |
| `decoder.int8.onnx`, `joiner.int8.onnx` | The ASR decoder and joiner |
| `vesperturn_int8.pt` | VesperTurn head, four members (the trunk) |
| `vesperturn_branch_int8.pt` | VesperTurn decision branch, four members, int8 |
| `vespersend.pt` | The send policy: a send network per preset and one commit network shared by all presets, each averaged over three members (28,818 parameters in all) |
| `vespervocalization_int8.pt` | VesperVocalization head (optional, see [Whispers](#whispers)) |

## Demo

Watch the 45-second video first: [VesperASR on YouTube](https://www.youtube.com/watch?v=iAGSRQjhzHE). To try it yourself:

```
python demo.py models                  # live: talk or whisper into the microphone (Ctrl+C to stop)
python demo.py models --wav file.wav   # a 16 kHz recording of your own, played in real time (--fast: unpaced)
```

The demo runs the default `balanced` preset (send, then commit) against a simulated LLM and TTS with adjustable delays. It shows your words coloured by whisper score, how sure the model is that you are done and what it is waiting for, and the conversation: when each turn was sent, cut-ins, backchannels and how many calls were dropped silently.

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

Every pause gets two decisions. **Send** hands the words to your LLM; **Commit** says start talking. Both fire on the first silent frame where a small network, reading the decision branch's outputs and the silence so far, has gathered enough confidence, and neither can fire before 0.16 s of silence or after 3 s. The silence is counted from the branch's own "still talking" output, so it starts about when the user stopped and not when a voice detector notices.

- the **send** network is trained on the consequence: a send before a pause ends costs a wasted LLM call, a send after a real end costs the wait, at the price the preset asks for;
- the **commit** network is trained on how long people actually wait: it is fed ratings of what a considerate listener would do at each pause (a short wait after a finished sentence, a longer one after a half-said thought), and a commit during a pause the user then continues costs more where the rating says that wait was too early;
- a pause that gets a send and then more speech is cancelled; if the words were already committed, `Cancel(committed=True)`.

| Preset | Characteristic |
|---|---|
| `instant` | Answers as soon as it can; the most wasted calls and cut-ins |
| `snappy` | Quick, with fewer wasted calls |
| `balanced` (default) | The general-purpose setting |
| `careful` | Waits longer on anything that might go on |
| `patient` | Waits the longest; hardly ever cuts in |

Measured on held-out sessions, as described in [Results](#send-policy):

| Preset | Wasted sends per turn end | Finished sentence: reply after the last word, median | p90 | Pauses the user went on after that got a commit |
|---|---|---|---|---|
| `instant` | 0.65 | 0.24 s | 0.88 s | 44% |
| `snappy` | 0.54 | 0.26 s | 1.12 s | 36% |
| `balanced` (default) | 0.47 | 0.52 s | 1.72 s | 24% |
| `careful` | 0.40 | 1.08 s | 3.00 s | 14% |
| `patient` | 0.25 | 1.92 s | 3.00 s | 8% |

Change preset at any time with `stream.policy.set_preset("patient")`. `price=`, `threshold=`, `reply_price=` and `reply_threshold=` override single numbers of a preset (`rt.stream("balanced", threshold=0.4)`). A wasted send is a send the user then talked over: the turn is cancelled and sent again whole when they finish. If your LLM calls are cheap, take `snappy` or `instant`; if a talk-over is costly, take `careful` or `patient`.

## Hold or complete

If you want one decision per frame instead of a preset, open the stream with `policy="threshold"`:

```python
stream = rt.stream(policy="threshold")                     # eot_threshold=0.5
stream = rt.stream(policy="threshold", eot_threshold=0.7)  # waits for more certainty
```

At every silent frame the turn counts as complete once the decision branch's end-of-turn probability (`stream.hazards[-1][0]`, the output scored on TurnBench) reaches `eot_threshold`; below it, the stream holds. `Send` and `Commit` then come together, the 0.16 s floor and the 3 s cap still apply, and a turn the user goes on after is cancelled as usual. The default, 0.5, is the end-of-turn threshold declared for TurnBench (0.501). Choosing the value that minimises the share of people left waiting plus the share of mid-thought pauses cut into, on half of the held-out cases behind the figure at the top, also gives 0.5.

It is simpler than the presets, and less careful. Measured as in the preset table above:

| Policy | Wasted sends per turn end | Finished sentence: reply after the last word, median | p90 | Pauses the user went on after that got a commit |
|---|---|---|---|---|
| `threshold`, 0.5 (default) | 0.66 | 0.24 s | 0.67 s | 46% |
| `threshold`, 0.6 | 0.48 | 0.24 s | 2.92 s | 34% |
| `threshold`, 0.7 | 0.29 | 0.26 s | 3.00 s | 20% |
| `balanced` preset, for comparison | 0.47 | 0.52 s | 1.72 s | 24% |

At 0.5 it behaves much like `instant`. A higher threshold cuts in less, but more finished sentences wait for the 3 s cap (17% at 0.7), because one probability cannot tell a slow but certain ending from an unfinished thought; the presets also read the kind of pause and the silence so far. Use it when you want a single, explainable switch or the decision that was benchmarked; otherwise use a preset. On the command line: `python vesperasr.py models speech.wav --threshold 0.5`.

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

While the agent is speaking, the decision branch's interruption output decides whether to barge in. It is meant to stop the agent only when the user intends to cut in: a backchannel such as "mm-hm" or "yeah" should not (see the held-out numbers in [Results](#barge-in) for how often it is wrong). The runtime emits one `Interrupt` when that output is at or above 0.92 and the user has been voiced for 0.16 s (Silero). Stop your TTS on it. It also cancels the work started from the last send.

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

**Leaving it out.** `VesperASR("models", vocalization=False)` neither loads nor runs the whisper head, and `vespervocalization_int8.pt` is then not needed. `Transcript.whisper` is `None`, `Transcript.segments` is empty and `Word.whisper` is 0, so code that reads them (like the examples here) needs a check. Words, sends and every other output are unchanged. The saving is tiny (2,163 parameters, an 18 KB file, one small projection per encoder frame), so there is little reason to remove it unless you want the file gone.

## Input handling and edge cases

`stream.push` accepts what real audio pipelines produce, so you do not need defensive code around it:

float32 or float64 in -1 to 1 or int16 PCM, any block length (even one sample), `(n, 1)` arrays and empty blocks are accepted; NaN or inf samples count as silence. Stereo or another type raises `ValueError`/`TypeError` with the fix in the message, `push` after `finish()` raises `RuntimeError` (open a new `Stream`), and a second `finish()` returns `[]`.

A wrong sample rate cannot be detected: resample to 16 kHz mono first. A missing release file raises `FileNotFoundError` naming the file; `device="cuda"` without a CUDA `torch`, or with an encoder that cannot use the GPU, raises `RuntimeError`; files from mixed releases give a `RuntimeWarning`. The runtime loads with `warmup=True` (about a second), which moves one-time CUDA and ONNX initialisation out of your first real chunk (on a GPU the worst first-chunk stall drops from about 440 ms to about 150 ms).

## Speed and devices

`VesperASR(models, device="auto" | "cpu" | "cuda", threads=None)`: `"cpu"` runs everything on the CPU, `"cuda"` runs the turn head and the encoder on the GPU and raises if the encoder cannot, `"auto"` (default) uses the GPU when it can and otherwise falls back with a warning that says why. The command line, `demo.py` and `example_agent.py` take `--gpu` and `--cpu`.

`python bench.py models speech.wav --gpu|--cpu` measures push time, tail-decode time and real-time factor on your machine.

| Device | Real-time factor | Push (280 ms block), median / p99 | Tail decode for a send | `finish()` |
|---|---|---|---|---|
| Intel i7-12700F, 6 threads | 0.28x (3.6x faster than real time) | 44 ms / 436 ms | 69 ms | 77 ms |
| NVIDIA RTX 5070 | 0.08x (12.5x faster than real time) | 9 ms / 127 ms | 68 ms | 74 ms |

Measured with `bench.py` on the first 90 s of a recorded call, pushed in 280 ms blocks, `instant` preset. On the CPU 1.2% of blocks took longer than the audio they carried, 0.3% on the GPU; a live loop that pushes blocks from a thread absorbs those.

- **GPU install:** `requirements-gpu.txt` pins a CUDA `torch` and `onnxruntime-gpu` (CUDA 12, cuDNN 9). `onnxruntime-gpu` replaces `onnxruntime`, so use a fresh environment or uninstall that first. If you create your own ONNX Runtime sessions, import `torch` first so the CUDA libraries are found. `rt.info` reports where each part runs.
- **CPU threads:** the default is a third of the cores, at most 6; set `threads=` to override.
- **GPU graphs:** on a CUDA device the turn head and the 560 ms encoder chunk run as recorded CUDA graphs, which is most of the GPU speed (0.22x without them). Probes, the first and the last chunk run on a CPU copy of the encoder, which keeps GPU memory down. If a graph cannot be recorded, a start-up check fails or an error occurs, that part falls back to the plain path; `VESPER_NO_GRAPH=1` turns the graphs off.
- **Memory:** about 2.5 GB of RAM after loading on a CPU and 3.6 GB on a GPU (it peaks near 4.5 GB while loading), and about 4.4 GB of GPU memory (3 GB without the graphs). A stream's own memory stays flat however long it runs: the per-frame outputs (`risk`, `why`, `hazards`, `acts`) keep the last 30 s (`rt.stream(history_s=60)` changes it, `None` keeps everything), with absolute frame indices.
- **Block size matters:** push audio in blocks of about 280 ms, as `demo.py` and `example_agent.py` do. 20 ms pushes run much slower (about 1.2x real time on the RTX 5070, below real time on the CPU).
- **Standby:** `rt.stream(standby=4.0)` (the default) puts the ASR to sleep after 4 s without sound (the voice detector or an energy rise over the noise floor, so whispers count). Silent chunks then cost no encoder or decoder pass and the turn head idles; a 65 s clip with a 25 s silent gap ran in about half the time. `standby=None` turns it off.
- **Fast ASR-ready path:** `rt.stream(fast=True)` is the default. It lets a send go out sooner by decoding the still-filling encoder chunk (see [How it works](#how-it-works)). `fast_margin=0.16` trades 140 ms for a more accurate last word; `fast=False` waits for the chunk to close.

## Reading every output

**VesperTurn head and decision branch** (per 20 ms frame):

| Output | How to read it |
|---|---|
| Doubt | `stream.risk[-1]`: how far the commit rule is from firing (1 while the user speaks and in the first 0.16 s of a pause, falling towards 0 as the reply gets closer; with `policy="threshold"`, 1 minus the end-of-turn probability) |
| Hazards | `stream.hazards`: per-frame end-of-turn and interruption probabilities of the user (the branch's) and of the agent side, the mean over the four members |
| Dialogue act | `stream.act(frame=-1, speaker=0, at="end")` returns `{turn, backchannel, floor_take, no_floor_take}`; `Send.act` is the reading at the send. It is informational and never changes a send. A backchannel is speech that holds no meaning for the conversation, is not acknowledged and does not change its course; it can be one sound or a full sentence |
| Pause reading | `stream.why[-1]`: probabilities of finished / finished then added more / mid-thought / trailed off; `Send.why` and `Commit.why` carry the reading at the event |
| Policy | `stream.policy`: `preset`, `price`, `threshold`, `reply_price`, `reply_threshold`, `set_preset(name)` (with `policy="threshold"`: `eot_threshold`); `stream.acts` holds the dialogue-act history |

**VesperVocalization head**: `Word.whisper` is 0 (normal) to 1 (whispered); `Transcript.segments` are runs of words with a label; `Transcript.whisper` carries `label`, `whispered_share`, `whisper_score`, `n_words`. `VocalizationReader.frame_scores(tap9_features)` gives per-frame scores.

**ASR and voice activity**: `stream.open_word` is the word still being spelled out; `stream.vad_prob` is `(Silero probability of the user channel, stream time)`.

## How it works

<img src="assets/how_it_works_light.svg#gh-light-mode-only" alt="How VesperASR works. Your audio goes to a Silero voice detector and to a frozen Nemotron streaming speech recognizer, which writes the transcript. Two small heads read the recognizer's inner layers: VesperTurn with its decision branch (are you still talking, is the thought finished, what kind of pause is it and how long would a person wait, and while the agent talks, do you intend to cut in rather than just backchannel) and optional VesperVocalization (whispered or not). A send policy makes two decisions per pause: Send, which gives your words to the LLM at the earliest sensible moment, and Commit, which starts the reply a little later; a send is cancelled if you go on." width="860">
<img src="assets/how_it_works_dark.svg#gh-dark-mode-only" alt="How VesperASR works. Your audio goes to a Silero voice detector and to a frozen Nemotron streaming speech recognizer, which writes the transcript. Two small heads read the recognizer's inner layers: VesperTurn with its decision branch (are you still talking, is the thought finished, what kind of pause is it and how long would a person wait, and while the agent talks, do you intend to cut in rather than just backchannel) and optional VesperVocalization (whispered or not). A send policy makes two decisions per pause: Send, which gives your words to the LLM at the earliest sensible moment, and Commit, which starts the reply a little later; a send is cancelled if you go on." width="860">

All of it is one `push(audio)` call. You bring the LLM and the voice.

| Component | Output | Parameters |
|---|---|---|
| Nemotron streaming ASR (frozen) | Transcript as normal, word timing, encoder features | 637,997,356 |
| **VesperTurn** (trunk) | Per 20 ms frame: turn-end and interruption hazards, dialogue act, resume risk | 76,095,508 |
| **VesperTurn decision branch** | Per 20 ms frame: end and interruption outputs, pause kind, how long a person would wait, whether the user is still talking | 22,023,520 |
| **Send policy** | Send and commit decisions, per preset | 28,818 |
| **VesperVocalization head** | Whispered or normal, per word | 2,163 |
| **Total** | | 736,147,365 |

**Inputs per 20 ms frame.** Mel features, Silero voice activity, voice-activity geometry features, and the encoder taps. The taps are PCA int8 codes of the latest complete 560 ms encoder chunk, so the head reads only meaning that a live system already has. The second voice-activity slot is for your agent: the runtime sets it from `stream.tts_playing`, never from audio, and the microphone signal must not contain the agent's voice.

**VesperTurn** is four independently trained members over the frozen encoder features. The decision branch is a copy of each member's last three transformer blocks with its own key/value caches and a few small heads, trained on the outcome of recorded conversations: what happened after each pause, what kind of pause it was, how long a considerate listener would wait, and whether the user was still speaking. Every output uses only audio that has already arrived, and each is the mean of the four members. At the end of a stream the runtime also sends the turn in progress if the user was voiced for at least 160 ms in the last 3 s.

**Send policy.** A small send network per preset and a commit network shared by all presets read the branch's outputs and the silence so far and give a per-frame chance of sending and of committing; each fires when the chance accumulated since the pause began reaches the preset's threshold (see [Choosing a preset](#choosing-a-preset)). The send also needs the recognizer, see ASR ready.

**ASR ready.** A send needs every word the user said. The runtime treats the ASR as ready once an encoder chunk that ends at least 0.16 s after the user's last voiced frame has been released. With `fast=True` (the default) it does not wait for the chunk to close: once the send policy would otherwise fire, it encodes the still-filling chunk from what has arrived (padded with silence to the encoder's 80 ms stride, committed state untouched), decodes the tail from a copy of the decoder state, and counts the ASR as ready when that probe has seen audio `fast_margin` (default 0) seconds past the last voiced frame. `fast_margin=0.16` trades 140 ms for a more accurate last word.

**VesperVocalization head** pools an encoder-layer-9 whisper score over each word's frames with attention. A run of words is labelled whispered when its mean logit clears a length-dependent bar. It never affects a send.

## Results

### Send policy

Measured on held-out sessions (OtoSpeech and Open Yap) with the int8 models; the presets are fitted on one half of them and every number is on the other half. Pauses and turn ends are the gaps after each aligned word of each speaker; a turn end is a gap of 3 s or more. The preset table is under [Choosing a preset](#choosing-a-preset): *Wasted sends* are sends the user then talked over, per turn end; the reply columns are the commit after finished sentences and the share of mid-turn pauses a commit cut into.

The figure at the top times the whole runtime on a narrower set of cases (complete sentences the partner answered, and mid-thought pauses), so its numbers differ from these.

On a 133 s recording of one person talking to a voice agent (our own demo call, nothing staged), `balanced` never committed or started talking inside a pause or a word, including through a 2 s silence after an "uh". Finished sentences were committed about 0.3 to 0.9 s after the last word. A lone, ambiguous "yeah" took longer, 1.9 s.

Caveats: the pause readings and the wait targets were labelled by language models from the words (training only), and checked on English held-out audio only; these sessions are two-party conversations, so single-speaker dictation may sit elsewhere on the curve.

### TurnBench v2 leaderboard

The [TurnBench v2](https://turnbench.sesame.com) hidden test set, scored by the TurnBench team at our declared thresholds. Rank is by AUC at +200 ms, out of 13 entries on 8 December 2026.

| Task | Rank | AUC +0 ms | **AUC +200 ms** | AUC +500 ms | Balanced accuracy at +200 ms |
|---|---|---|---|---|---|
| End of turn | **3rd of 13** | 0.781 | **0.823** | 0.840 | 0.749 |
| Interruption | **4th of 13** | 0.597 | **0.801** | 0.892 | 0.738 |

The interruption entry uses the benchmark readout described below. How the files were made, and what the model hears, is in [TURNBENCH.md](TURNBENCH.md).

### Dev-set benchmark

TurnBench v2 development set, scored with its own AUC at +200 ms (each frame's end-of-turn or interruption probability, ranked against its negatives); the models were never fitted on it. These are our dev scores; the leaderboard's test scores are in the table above.

| Task | Output | AUC at +200 ms |
|---|---|---|
| End of turn | branch end-of-turn output | 0.815 |
| Interruption | branch interruption output | 0.738 |
| Interruption, benchmark readout | interruption output blended with the "user is speaking now" output | 0.807 |

**Why there is a separate benchmark readout.** On the dev set, how long speech goes on after the onset predicts the interruption labels better than our output does. We do not know why; it may be the benchmark's labelling style or its mix of recordings, and we have not tested which. The labels also depend on what happens seconds later, while the score is read 200 ms after the onset.

The first two rows use the product's own definition only. The third adds the "user is speaking now" output to the interruption output: a fixed readout with no fitted weights, chosen by looking at the dev set (it held on both halves) and with no gain on our own held-out sessions. It is a benchmark-only option, reported separately and never presented as how the product behaves.

### Barge-in

Interruption stops on held-out overlaps (stop at the first frame with the output over the threshold, user voiced 0.16 s): the threshold 0.92 stops talking wrongly on 0.7% of overlaps that were not take-overs while catching 37% of real take-overs within 1.5 s, median 0.42 s after the onset.

## Precision

VesperTurn, its decision branch and VesperVocalization are W8A8 quantization-aware trained and ship as int8; the send policy is fp32 (28,818 parameters, CPU). The backbone is the Nemotron streaming encoder in a mixed int8/fp16-weight ONNX export with fp32 arithmetic. The encoder-feature projection is `assets/nem_taps.npz`.

## Training data

**No training data or datasets are included in this release.** It consists of code, model weights and runtime assets only. The corpora and models named below are available from their respective providers under their own terms (see [Licences](#licences)).

| Corpus | Role |
|---|---|
| OtoSpeech full-duplex 280h | Training and validation |
| Open Yap 1k | Training and validation |

Sessions were split into training, held-out and validation sets by session. The numbers above are on held-out sessions. Each head had 2,000 steps of quantization-aware training on sessions encoded with the int8 backbone. The decision branch and the send policy were trained on the same encoded sessions.

**Training labels.** Turn labels come from [Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it) (QAT w4a16 build, served with vLLM), which rated segments from OtoSpeech and Open Yap as one of four moves: Turn, Backchannel, floor-taking interruption or non-floor-taking interruption. A classifier trained on those ratings extended them to the remaining voice-activity segments. Resume-risk targets come from the future voice activity of the same conversation.

**Decision-branch targets.** The branch learned from what happened after each pause (did the speaker go on, did the other take the floor), pause explanations labelled by Qwen from the words and the later audio, and ideal-wait ratings: [Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it) rated how long a considerate listener would wait at each ending, and two cross-fitted [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) adapters reproduced those ratings for every pause. A third Qwen2.5-0.5B-Instruct adapter, distilled from Gemma's ratings, scores how likely the sentence was finished at the last word before each pause; the branch learns that score as an auxiliary target, never as an input. These text models are used for training only.

**Whisper data.** The VesperVocalization head is trained on Qwen3-TTS whisper speech against TTS normal speech, in ten languages.

## Files

| File | Contents |
|---|---|
| `vesperasr.py` | Runtime: front-end, ONNX encoder and decoder, VesperTurn, VesperVocalization, `Stream` events and a command line |
| `vesper_send_policy.py` | The send policy and presets, and the hold-or-complete threshold policy |
| `vesper_turn_branch.py` | The decision branch, run with the four members as one batched network; on a GPU its steps are recorded as CUDA graphs |
| `vesper_graph_encoder.py` | The GPU encoder path: one 560 ms chunk per CUDA graph, with the plain encoder as the fallback |
| `make_gpu_encoder.py` | Writes `encoder_taps_gpu.onnx` from the encoder (needs the `onnx` package; the release already contains the file) |
| `vesper_turn_batched.py` | The four turn-head members run as one batched network |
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
| `TURNBENCH.md` | Write-up of the TurnBench v2 entry: model, inputs, thresholds and the causality test |
| `LICENSE`, `LICENSE-OpenMDW-1.1`, `NOTICE`, `CITATION.cff` | Our MIT licence, NVIDIA's OpenMDW-1.1 licence for the backbone files, third-party notices, citation details |
| `assets/` | Silero VAD (ONNX), mel filterbanks, token list, encoder-feature projection, figures |

## Contact

Email [Xsysrith@gmail.com](mailto:Xsysrith@gmail.com), or join [Xsysrith Dev on Discord](https://discord.gg/g3FhBJSSV3). Bugs and feature requests: [GitHub Issues](https://github.com/Xsysrith/VesperASR/issues).

## Licences

**This project.** The code, the three heads and the send policy are released under the [MIT License](LICENSE), copyright (c) 2026 Xhaiden Anderson (Xsysrith). You may use, change and ship them in commercial and closed-source products. Keep the copyright line and licence text with copies. A mention or citation (see `CITATION.cff`) is appreciated but not required. [`NOTICE`](NOTICE) lists the third-party files below and the notices that go with them.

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
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | Adapter-tuned graders that reproduce Gemma's ideal-wait ratings for the decision branch's reply targets, and a completeness scorer (auxiliary training target) | Apache 2.0 |
| [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) | Synthetic whispered and normal speech for the VesperVocalization head | Apache 2.0 |
