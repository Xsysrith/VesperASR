"""A voice-agent loop around VesperASR that mirrors a production pipeline. Copy this file and replace `llm_stream` and `speak`.

    python example_agent.py [models]                     microphone (Ctrl+C to stop)
    python example_agent.py [models] --wav FILE          a 16 kHz mono recording of yourself
    python example_agent.py [models] --preset careful    instant | snappy | balanced (default) | careful | patient
    --gpu / --cpu force a device (the default uses the GPU if torch sees one)

VesperASR decides when the user is done; this file is the other half, the LLM and the TTS, and how to get the most out of a pipeline that speculates.

Every preset sends early and commits separately.

    Send        the user probably finished: start the LLM on the transcript now. The reply is generated but not yet allowed out.
    Commit      the user has certainly finished: release the reply. The LLM and the first TTS sentence already ran during the wait.
    Cancel      the user went on. Before the commit, nobody heard anything: drop the work silently (the cost is one LLM call). After it, stop the speech.
    Interrupt   the user talks over the agent while it speaks: stop the TTS now and keep only what was actually said in the history
    Duck        (stream(duck=True)) the user just made a sound over the agent: lower the TTS volume;   Unduck: they stopped, restore it

What the pipeline does around those events, each of which is a few lines below:
    1. Work starts at the Send, output waits at a gate until the Commit. A generation nobody heard costs one LLM call and nothing audible.
    2. A new transcript always wins: the previous generation is cancelled, and its transcript is already part of the new one.
    3. The LLM streams; each finished sentence goes to the TTS at once, so the first sound waits for one sentence, not for the whole reply.
    4. History is token-budgeted and trimmed in one step to a lower target, so the prompt prefix stays byte-identical between turns and the provider's
       prefix cache keeps hitting. A turn joins the history only once it was heard; an interrupted reply joins as just the part that was spoken.
    5. If the first sentence takes too long after the commit, a short filler line is spoken instead of silence.
    6. Per turn it logs the hold (send to commit), the time to first audio after the commit, and at the end the calls, silent cancels and talk-overs.
"""
import argparse
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vesperasr import Cancel, Commit, Duck, Interrupt, Send, Transcript, Unduck, VesperASR, Word

SYSTEM = "You are a voice assistant. Reply in short spoken sentences."     # keep it fixed: a stable prefix is what the provider caches
HISTORY_TOKENS = 8000          # budget for the history, estimated at about 4 characters a token
HISTORY_TRIM_TO = 0.75         # trim down to this fraction in one step, so the prefix stays identical for the following turns
FIRST_SENTENCE_TIMEOUT_S = 4.5
FILLER = "Give me a second."


def llm_stream(messages, whisper):
    """stand-in for your language model: yield the reply sentence by sentence as it is generated. `messages` is the system prompt, the history and the user turn"""
    time.sleep(0.4)                                        # time to first token
    user = messages[-1]["content"]
    for part in (f"You said {user!r}.", "Here is a second sentence to show the streaming." + (" Quietly." if whisper else "")):
        yield part
        time.sleep(0.25)


def speak(sentence, stop):
    """stand-in for your text-to-speech: play one sentence, return early when `stop` is set. Returns whether it finished. Replace the sleep with real playback"""
    print(f"  agent says: {sentence}")
    for _ in range(int(max(len(sentence) / 15, 0.5) * 10)):
        if stop.is_set():
            return False
        time.sleep(0.1)
    return True


def trim(history):
    """drop the oldest turns in one step once the budget is passed; the cut lands on a user message so the history never opens on an orphaned reply"""
    cost = lambda m: len(m["content"]) // 4 + 4
    if sum(map(cost, history)) <= HISTORY_TOKENS:
        return
    keep, cut = 0, len(history)
    while cut > 1 and keep + cost(history[cut - 1]) <= HISTORY_TOKENS * HISTORY_TRIM_TO:
        keep += cost(history[cut - 1]); cut -= 1
    cut = next((i for i in range(min(cut, len(history) - 1), len(history)) if history[i]["role"] == "user"), cut)
    del history[:cut]


class Generation:
    """one reply: the LLM thread produces sentences, the player thread speaks them once the gate opens"""

    def __init__(self, agent, text, whisper):
        self.agent, self.text, self.whisper = agent, text, whisper
        self.sentences = queue.Queue()                     # finished sentences, then None
        self.gate = threading.Event()                      # set at the Commit
        self.stop = threading.Event()                      # set to cancel: ends the LLM loop and the speech
        self.spoken = []                                   # the sentences that were played to the end
        self.t_send = time.time(); self.t_commit = None; self.t_audio = None
        self.committed = False
        threading.Thread(target=self.generate, daemon=True).start()
        threading.Thread(target=self.play, daemon=True).start()

    def generate(self):
        messages = [{"role": "system", "content": SYSTEM}, *self.agent.history, {"role": "user", "content": self.text}]
        try:
            for sentence in llm_stream(messages, self.whisper):
                if self.stop.is_set():
                    return
                self.sentences.put(sentence)               # the TTS can start on this while the LLM writes the next one
        except Exception as e:                             # a failed LLM call ends the reply instead of leaving the player waiting
            print(f"  LLM error: {e}")
        finally:
            self.sentences.put(None)                       # always end the queue: the player stops on it

    def play(self):
        while not self.gate.wait(0.05):                    # speculative: everything above has already run; nothing is heard before the Commit
            if self.stop.is_set():
                return
        try:
            first = self.sentences.get(timeout=FIRST_SENTENCE_TIMEOUT_S)
        except queue.Empty:
            first = FILLER                                 # a slow LLM: say something short instead of leaving a silence
        self.agent.set_playing(True)
        while first is not None and not self.stop.is_set():
            self.t_audio = self.t_audio or time.time()
            if not speak(first, self.stop):
                break
            self.spoken.append(first)
            first = self.sentences.get()
        self.agent.set_playing(False)
        self.agent.finished(self)

    def cancel(self):
        self.stop.set()


class Agent:
    def __init__(self, stream):
        self.s = stream; self.history = []; self.gen = None
        self.calls = self.silent = self.talk_overs = self.turns = 0; self.holds = []; self.firsts = []

    def set_playing(self, on):
        self.s.tts_playing = on                            # tell the stream whether the TTS is playing

    def finished(self, gen):
        """the reply was heard (or cut short): it joins the history as far as it was heard"""
        if gen is not self.gen and gen.stop.is_set() and not gen.spoken:
            return
        self.history += [{"role": "user", "content": gen.text}, {"role": "assistant", "content": " ".join(gen.spoken) or "(interrupted)"}]
        trim(self.history)
        if gen.t_audio and gen.t_commit:
            self.firsts.append(gen.t_audio - gen.t_commit)
        self.turns += 1

    def drop(self):
        if self.gen:
            self.gen.cancel()

    def on(self, e):
        if isinstance(e, Word):
            print(f"  heard: {e.text}")
        elif isinstance(e, Send):
            print(f"  send: the user looks done (risk {e.risk:.2f}, {e.reason}); starting the LLM")
        elif isinstance(e, Transcript):
            self.drop()                                    # a new transcript wins; it already holds the earlier words
            self.calls += 1
            self.gen = Generation(self, e.text, e.whisper is not None and e.whisper.label == "whispered")
        elif isinstance(e, Commit):
            if self.gen and not self.gen.committed:
                self.gen.committed = True; self.gen.t_commit = time.time()
                self.holds.append(self.gen.t_commit - self.gen.t_send)
                print(f"  commit: released after holding {self.holds[-1] * 1000:.0f} ms behind the LLM")
                self.gen.gate.set()
        elif isinstance(e, Cancel):
            if e.committed:
                self.talk_overs += 1; print("  cancel: the user went on after the reply was released, stopping it")
            else:
                self.silent += 1; print("  cancel: the user went on before the commit, dropped silently")
            self.drop()
        elif isinstance(e, Duck):
            print("  duck: lowering the agent's volume")             # set your TTS gain here, e.g. tts.volume = 0.25
        elif isinstance(e, Unduck):
            print("  unduck: volume back up")                         # tts.volume = 1.0
        elif isinstance(e, Interrupt):
            print("  interrupt: the user is cutting in, stopping the agent")
            self.drop()

    def report(self):
        if not self.calls:
            return
        mean = lambda xs: f"{sum(xs) / len(xs) * 1000:.0f} ms" if xs else "n/a"
        print(f"\n{self.calls} LLM calls, {self.silent} dropped silently before the commit, {self.talk_overs} talk-overs, {self.turns} turns heard;"
              f" mean hold {mean(self.holds)}, mean first audio after the commit {mean(self.firsts)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="A voice-agent loop around VesperASR with a stand-in LLM and TTS.")
    ap.add_argument("models", nargs="?", default="models", help="folder holding the release files (default: models)")
    ap.add_argument("--wav", help="a 16 kHz mono recording instead of the microphone")
    ap.add_argument("--preset", default="balanced", choices=("instant", "snappy", "balanced", "careful", "patient"))
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--gpu", action="store_true", help="force the GPU (default: used if torch sees one)")
    where.add_argument("--cpu", action="store_true", help="force the CPU")
    a = ap.parse_args(argv)
    if a.wav and not Path(a.wav).is_file():
        sys.exit(f"{a.wav}: no such file")
    whisper = any(Path(a.models).rglob("vespervocalization_int8.pt"))       # the whisper head is optional
    try:
        rt = VesperASR(a.models, device="cuda" if a.gpu else "cpu" if a.cpu else "auto", vocalization=whisper)   # load once, share between conversations
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        sys.exit(str(e))
    agent = Agent(rt.stream(a.preset, duck=True))                                   # one stream per conversation
    if a.wav:
        import soundfile as sf
        audio, rate = sf.read(a.wav, dtype="float32", always_2d=True)
        if rate != 16000:
            sys.exit(f"{a.wav} is {rate} Hz: resample to 16 kHz first")
        audio = audio[:, 0]
        blocks = (audio[i:i + 4480] for i in range(0, len(audio), 4480))
    else:
        import sounddevice as sd
        q = queue.Queue()
        sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=4480, callback=lambda x, *_: q.put(x[:, 0].copy())).start()
        blocks = iter(q.get, None)
        print("listening, Ctrl+C to stop")
    try:
        for block in blocks:
            for e in agent.s.push(block):
                agent.on(e)
    except KeyboardInterrupt:
        pass
    for e in agent.s.finish():
        agent.on(e)
    time.sleep(3.0)
    agent.report()


if __name__ == "__main__":
    main()
