# VesperASR on TurnBench v2

VesperASR (model VesperASR-0.7B-EOU: NVIDIA Nemotron 3.5 ASR Streaming 0.6B, frozen, plus 98M parameters of VesperASR heads) is a streaming speech recognizer for voice agents that also decides when the user has finished speaking and when they mean to cut in. This page describes the model behind its TurnBench v2 entry and how the four probability files were made. Code, weights and runtime: [github.com/Xsysrith/VesperASR](https://github.com/Xsysrith/VesperASR).

For these files the turn model hears **the speaker's own audio and nothing from the other channel**.

## Results

**Hidden test set**, scored by the TurnBench team at the declared thresholds ([leaderboard](https://turnbench.sesame.com)). Rank is by AUC at +200 ms, out of 13 entries on 8 December 2026.

| Task | Rank | AUC +0 ms | **AUC +200 ms** | AUC +500 ms | Balanced accuracy at +200 ms |
|---|---|---|---|---|---|
| End of turn | **3rd of 13** | 0.781 | **0.823** | 0.840 | 0.749 |
| Interruption | **4th of 13** | 0.597 | **0.801** | 0.892 | 0.738 |

**Development set** (38 conversations), official scorer; the TurnBench team reproduced these numbers exactly.

| Task | AUC +0 ms | **AUC +200 ms** | AUC +500 ms | Balanced accuracy at +200 ms | Declared threshold |
|---|---|---|---|---|---|
| End of turn | 0.791 | **0.815** | 0.824 | 0.745 | 0.501 |
| Interruption | 0.650 | **0.807** | 0.878 | 0.755 | 0.913 |

The interruption file uses a benchmark readout described [below](#interruption-readout). Without it, the model's own interruption output scores 0.616 / 0.738 / 0.830 (+0 / +200 / +500 ms).

## What the model sees

| | Used |
|---|---|
| The speaker's sound, voice activity and recognizer features | yes |
| The other speaker's audio, voice activity, words or timing | no |
| Anything after the frame being scored | no |

Each speaker of each conversation is run on their own, as the user. The input that a live system would fill with the agent's own speech is left empty.

## Model

| Part | Role |
|---|---|
| Nemotron streaming ASR (frozen, int8) | Transcript and encoder features, released in 0.56 s chunks |
| VesperTurn trunk | A shared reading of the last 30 s from mel features, voice activity and encoder features |
| Decision branch (int8) | Per 20 ms frame: end-of-turn and interruption scores, plus auxiliary outputs |

The scores are the mean of four ensemble members. Parameter counts are in the [README](README.md#how-it-works).

## Training data and labels

**Data.** OtoSpeech full-duplex 280h and Open Yap 1k, two-person English conversations with each speaker on their own channel. Sessions are split into training, held-out and validation sets; held-out sessions are never used in a training step, and the numbers in the README are on them.

**Turn labels.** A language model ([Gemma 4 12B-it](https://huggingface.co/google/gemma-4-12B-it)) read the words and the surrounding audio timing and rated segments of each conversation as one of four moves: a turn, a backchannel, an interruption that takes the floor, or one that does not. A classifier trained on those ratings extended them to the remaining voice-activity segments, so every speech segment in the corpora has a label.

**What the model is trained to predict.** Per 20 ms frame, from the speaker's own audio only:
- whether the speaker's turn ends here, and whether a coming onset is a real interruption (the two outputs scored on TurnBench);
- what happens after a pause: whether the speaker goes on, and whether the other takes the floor, read from the future voice activity of the same recording;
- what kind of pause it is and how long a considerate listener would wait there, rated by language models from the words and the later audio;
- how likely the sentence was finished at the last word before each pause, scored by a small language model (Qwen2.5-0.5B with an adapter, distilled from the larger model's ratings) and learned only as an auxiliary target.

These language models and the future audio are used to make training targets only. Nothing of them is available to the model when it runs.

**Training.**
1. The recognizer is frozen; its encoder features are computed once from sessions encoded with the int8 backbone.
2. The VesperTurn trunk reads those features together with mel features and voice activity. Its decision branch is a copy of the trunk's last blocks with small output heads, trained on the targets above, with a ranking loss on the moments 200 ms into a pause or an overlap (the moments TurnBench scores).
3. Quantization-aware steps follow, so the model runs in int8.
4. Four members are trained independently; the scores are their mean.

**What was and wasn't used.** No TurnBench audio or labels, and none of otoSpeech-104h, were used to train any weights. The TurnBench development split was used to choose the declared thresholds, the interruption readout below, and between our own candidate configurations (this one, with the second-speaker slot left empty, over one that supplies the other speaker's voice activity); no weights were fitted on it.

## How the files are made

- Frame rate 50 per second. Frame *i* uses audio up to (*i* + 1) × 20 ms and nothing later. Each array has exactly `floor(duration × 50)` values.
- **End-of-turn file:** the branch's end-of-turn output.
- **Interruption file:** see below.
- No combiner or calibration is fitted on the benchmark.

### Interruption readout

On the development set, how long speech continues after an onset predicts the interruption labels better than the model's own output does. Our training labels are by meaning, so this cue adds nothing on our own held-out sessions. The submitted interruption file therefore adds the branch's "the user is speaking now" output to its interruption output in the logit domain, a fixed sum with no fitted weights. We chose it by looking at the development set. It is a benchmark readout, not how the product behaves; the product's own interruption output is the 0.738 row above.

### Thresholds

Declared thresholds are the ones the benchmark's own routine picks for the baselines: the value that maximizes balanced accuracy on the development decision points at +200 ms.

## Causality

Causality is a term of submission, so we tested it from the audio up, on two development conversations, both channels each.

1. **Features.** We cut the audio at three points not aligned to any frame or chunk boundary, re-extracted mel, voice activity and encoder codes from the cut audio, and compared them with the full-length extraction. All 12 cuts were bit-identical for every frame the model can read at the cut (the encoder releases a chunk only when its 0.56 s of audio is complete).
2. **Model.** We ran the full model on a recording whose future, from an arbitrary frame onwards, was replaced by another speaker's features, by zeros, and by maximum values. Every frame before that point was bit-identical to the unmodified run; frames after it changed.

The scores are not bit-reproducible across processing chunk sizes or batch composition (int8 activation scales and kernel shapes): changing the chunk size on identical data moves outputs by up to about 0.04 in logit units. This is numerical noise, not dependence on later audio.

## Limits

- Trained on two-person English conversations.
- Interruption at the onset itself (+0 ms) is weak: 20 ms in, there is little to hear.
- The development set is small (38 conversations) and was looked at during development; thresholds and the interruption readout were chosen on it.
- The interruption readout leans on speech duration, which the benchmark's labels reward and our own labels do not.
- The benchmark scores one decision per point at +200 ms. It does not measure how long a system waits, how much it wastes, or whether it waits sensibly when the user is mid-thought, which is what VesperASR's send policy is for ([README](README.md)).
