# VesperASR on TurnBench v2

**VesperASR-Adaptive-EOU** (NVIDIA Nemotron 3.5 ASR Streaming 0.6B, frozen, plus 20M parameters of VesperASR heads) is a streaming speech recognizer for voice agents that also decides when the user has finished speaking and when they mean to cut in. It is our second entry and a new model, not an update of the first (VesperASR-0.7B-EOU). Code, weights and runtime: [github.com/Xsysrith/VesperASR](https://github.com/Xsysrith/VesperASR).

## What changed from the first entry

| | First entry | This entry |
|---|---|---|
| Model | VesperASR-0.7B-EOU | VesperASR-Adaptive-EOU |
| Heads on top of Nemotron | 98M, a four-member ensemble | 20M, one network |
| Test AUC at +200 ms, end of turn / interruption | 0.823 / 0.801 | **0.872 / 0.831** |
| Dev AUC at +200 ms, end of turn / interruption | 0.815 / 0.807 | **0.864 / 0.832** |
| Words to the LLM after a finished sentence, median (`balanced`) | 0.49 s | 0.33 s |

- A new turn network, a fifth of the size of the first.
- It looks into audio the recognizer has not finished processing, so the newest sound counts sooner.
- It can hear the other speaker's audio when the task allows it, as this one does, and learns from a teacher that always did. The live runtime only reads when the agent speaks.
- Part of its training audio went through a simulated phone line before the recognizer read it. The first model had no phone augmentation.
- It learns what happened after each pause and how long a considerate listener would have waited there.

## Results

**Development set** (38 conversations), official scorer.

| Task | AUC +0 ms | **AUC +200 ms** | AUC +500 ms | Balanced accuracy at +200 ms | Declared threshold |
|---|---|---|---|---|---|
| End of turn | 0.833 | **0.864** | 0.866 | 0.795 | 0.306 |
| Interruption | 0.702 | **0.832** | 0.911 | 0.774 | 0.282 |

**Hidden test set**, scored by the TurnBench team at our declared thresholds (EOT 0.306, INT 0.282); 15 December 2026. They reproduced the dev numbers above exactly.

| Task | Rank | AUC +0 ms | **AUC +200 ms** | AUC +500 ms | Balanced accuracy at +200 ms |
|---|---|---|---|---|---|
| End of turn | **6th of 16** | 0.824 | **0.872** | 0.875 | 0.801 (953 shifts, 1,101 holds) |
| Interruption | **6th of 16** | 0.682 | **0.831** | 0.917 | 0.752 (735 interruptions, 11,719 backchannels) |

The first entry, VesperASR-0.7B-EOU (model files 1.0.1), scored 0.823 / 0.801 on test at +200 ms (3rd and 4th of 13 on 8 December 2026). Ranks depend on which entries exist on the day, and more were added in between.

## What the model sees

| | Used |
|---|---|
| The speaker's sound, voice activity and recognizer features | yes |
| The other speaker's audio, recognizer features and voice activity | yes (the live runtime: voice activity only) |
| Anything after the frame being scored | no |

Each speaker of each conversation is run in turn as the user, with the other channel as the second speaker. The interruption score also averages in a second run with the other channel left empty. With the second channel left empty throughout (same readouts, no combiner), dev AUC at +200 ms is 0.844 (end of turn) and 0.814 (interruption).

## Training data and labels

**Data.** OtoSpeech full-duplex 280h and Open Yap 1k, two-person English conversations with each speaker on their own channel. Sessions are split into training, held-out and validation sets; held-out sessions are never used in a training step.

**Labels and targets** are our own, made from the recordings with openly licensed language models ([Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it), [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)) and from what happens next in each conversation. These models and the future audio are used in training only.

**What was and wasn't used.** Both corpora are licensed for commercial use. No TurnBench audio or labels, and none of otoSpeech-104h, were used to train any weights. The TurnBench development split was used to choose the checkpoint of the new model (files 1.0.2), the declared thresholds, which of the model's readouts scores interruptions, and the averaging of the two runs for interruptions; no weights were fitted on it.

## How the files are made

- Frame rate 50 per second. Frame *i* uses audio up to (*i* + 1) × 20 ms and nothing later. Each array has exactly `floor(duration × 50)` values.
- **End-of-turn file:** the end-of-turn output combined with the model's forecast of whether the user will be talking shortly after (the runtime's end-of-turn probability), then adjusted by a small linear combiner that also reads the other channel. The combiner was fitted on our own held-out conversations, reads nothing after the scored frame and is released as `turnbench_combiner.py`. On dev it moves end of turn at +200 ms from 0.856 to 0.864, within the set's noise. The live runtime does not run it.
- **Interruption file:** the forecast of how much of the floor the user is about to hold, averaged between a run with the other channel heard and one with it left empty (0.826 to 0.832 on dev, within the set's noise).
- **Recognizer looks.** The files use every early look at the unfinished audio. The live runtime makes only some of them, to save compute, so its outputs can differ slightly.
- No weights or calibration are fitted on the benchmark.

The floor forecast scores higher on TurnBench dev than the dedicated interruption output, so the file uses it; the runtime's barge-in reads the dedicated output, which catches more real take-overs on our held-out conversations.

### Thresholds

Declared thresholds are the value that maximizes balanced accuracy on the development decision points at +200 ms.

## Reproducing the dev files

`turnbench_run.py` makes `probs-eot.json` and `probs-int.json` from the new model (files 1.0.2) and the public dev set:

```
pip install -r requirements.txt pyarrow huggingface_hub torchaudio
python get_models.py --turnbench
hf auth login          # the dev set is gated on Hugging Face
python turnbench_run.py --out turnbench_out
```

Score the two files with the scorer in the TurnBench repository. The script drives the 1.0.3 runtime with the new model and then runs the turn network again with the other speaker's audio, which needs two small layers the runtime leaves out (`turnbench_twoside_int8.pt`). The files we submit came from our training code at full precision, so the scores differ a little: on dev the script gives 0.864 for end of turn (submitted files: 0.864) and 0.831 for interruption (submitted: 0.832).

TurnBench asks every entry to be reproducible from its own README, and publishes its baselines' dev probabilities; this is that path for the dev set. The hidden test files are not part of it: the TurnBench team scores those, and we share ours only with them.

## Causality

Causality is a term of submission.
It was tested on two development conversations at three cut points each: everything after the cut was replaced with other audio and features, and the inputs, model outputs and combiner output before the cut were compared. None of the 8,708 recognizer looks, 81,616 model frames or combined values before a cut changed, while later ones did.

## Limits

- Trained on two-person English conversations.
- Interruption at the onset itself (+0 ms) is weak: there is little to hear.
- The development set is small (38 conversations) and was looked at during development; the checkpoint, the thresholds, the interruption readout, the two-run average and the use of the combiner were chosen on it, so the dev figures lean optimistic.
- The benchmark scores one decision per point. It does not measure how long a system waits, how much it wastes, or whether it waits sensibly when the user is mid-thought, which is what VesperASR's send policy is for ([README](README.md)).
