"""VesperASR live demo: talk (or whisper) into the microphone and watch the turn model work. The LLM and TTS are simulated.

    python demo.py [models]               microphone (Ctrl+C to quit)
    python demo.py [models] --wav FILE    your own 16 kHz recording, played in real time (--fast: unpaced)

Every preset sends early and starts the reply separately; `--preset` picks one (default "balanced"), or `--threshold 0.5` swaps them for one hold-or-complete threshold.
Press h in the demo for what the screen shows and for the keys; `--help` lists the options. NO_COLOR=1 gives plain text.
"""
import argparse
import os
import queue
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

FR = 0.02                                   # seconds per runtime frame
BLOCK_S = 0.28                              # audio pushed per step
COLOR = not os.environ.get("NO_COLOR")
HEAT = [33, 39, 110, 250, 215, 209, 196]    # blue (normal) to red (whispered)
GRANS = ("word", "segment", "utterance")
PRESETS = ("instant", "snappy", "balanced", "careful", "patient")


def enable_ansi():
    """switch the Windows console to ANSI escape codes"""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.GetStdHandle.restype = ctypes.c_void_p
        handle, mode = ctypes.c_void_p(k.GetStdHandle(-11)), ctypes.c_ulong()
        k.GetConsoleMode(handle, ctypes.byref(mode))
        k.SetConsoleMode(handle, mode.value | 4)
    except Exception:                  # the colours are optional
        pass


# ---- text helpers ----
def c(code, s):
    return f"\033[{code}m{s}\033[0m" if COLOR else s


def dim(s):
    return c(2, s)


def bold(s):
    return c("1", s)


def green(s):
    return c("1;38;5;41", s)


def yellow(s):
    return c("1;38;5;220", s)


def cyan(s):
    return c("38;5;45", s)


def red(s):
    return c("1;38;5;203", s)


def heat(x, s):
    return c(f"1;38;5;{HEAT[min(int(x * len(HEAT)), len(HEAT) - 1)]}", s)


def whisper_heat(score):
    """colour value of a word's whisper score; only scores past the head's lowest threshold read as whispered"""
    return 0.0 if score < 0.94 else min((score - 0.94) / 0.06, 1.0) * 0.4 + 0.6


def ms(x):
    return f"{x * 1000:.0f} ms"


def fit(s, n):
    """truncate a string that may hold escape codes to n visible characters"""
    out, visible, i = "", 0, 0
    while i < len(s) and visible < n:
        if s[i] == "\033":
            j = s.index("m", i)
            out += s[i:j + 1]
            i = j + 1
        else:
            out += s[i]
            visible += 1
            i += 1
    return out + ("\033[0m" if COLOR else "")


def wrap(s, n):
    """break a string that may hold escape codes into lines of at most n visible characters; an open colour is carried over"""
    lines, cur, used, state = [], [], 0, ""
    for token in s.split(" "):
        visible, i, before = 0, 0, state
        while i < len(token):
            if token[i] == "\033":
                j = token.index("m", i)
                code = token[i:j + 1]
                state = "" if code == "\033[0m" else state + code
                i = j + 1
            else:
                visible += 1
                i += 1
        if cur and used + visible + 1 > n:
            lines.append(" ".join(cur) + ("\033[0m" if before and COLOR else ""))
            cur, used = [], 0
            token = before + token
        cur.append(token)
        used += visible + 1
    if cur:
        lines.append(" ".join(cur))
    return lines


def word_colors(e, granularity):
    """colour value per word of a transcript: the word's own score, its segment's label, or the utterance's label"""
    if granularity == "utterance" and e.whisper is not None:
        return [float(e.whisper.label == "whispered")] * len(e.words)
    if granularity == "segment" and sum(g.n_words for g in e.segments) == len(e.words):
        return [float(g.label == "whispered") for g in e.segments for _ in range(g.n_words)]
    return [whisper_heat(w.whisper) for w in e.words]


def spaced(words, colors, min_gap=0.15):
    """coloured words, with each pause of min_gap seconds or more shown between them"""
    out = []
    for i, word in enumerate(words):
        if i:
            gap = word.start - words[i - 1].end
            if gap >= min_gap:
                out.append(yellow(f"[{ms(gap)}]"))
        out.append(heat(colors[i], word.text))
    return " ".join(out)


def sent_after(wait):
    if wait is None:
        return "no pause measured"
    return "sent at once" if wait < 0.02 else f"sent {ms(wait)} after you stopped"


def bar(x, n, threshold):
    cells = ["#" if i < int(round(min(max(x, 0.0), 1.0) * n)) else "." for i in range(n)]
    mark = min(int(threshold * n), n - 1)
    if cells[mark] != "#":
        cells[mark] = "|"
    text = "".join(cells)
    return green(text) if x >= threshold else text


def emit(lines, width, footer=0):
    """draw one frame no taller than the window; the last `footer` lines are always kept"""
    height = max(shutil.get_terminal_size((80, 24)).lines - 1, 5)
    if len(lines) > height:
        lines = lines[:max(height - footer, 1)] + (lines[-footer:] if footer else [])
    sys.stdout.write("\033[H" + "\n".join(fit(x, width) + "\033[K" for x in lines) + "\033[J")
    sys.stdout.flush()


# ---- simulated agent ----
REPLIES = [
    "This is a simulated reply. Sure, I can help with that.",
    "This is a simulated reply, not from a real model. Sure, I can help with that. Let me walk you through the main options first. "
    "Once I know what you care about, I can suggest the best next step for you.",
    "This is a simulated reply, written in advance and read out by no real voice. Sure, I can help with that. Let me walk you through the main options first. "
    "There are three things worth knowing before you decide. The first is how much time you have, and the second is what you care about most. "
    "Once I know that, I can suggest the best next step for you. Take your time, and tell me which of those matters more.",
]
# key -> (FakeAgent attribute, step), and the lowest value of each attribute
AGENT_KEYS = {"1": ("ttft", -0.1), "2": ("ttft", 0.1), "3": ("tok_rate", -10.0), "4": ("tok_rate", 10.0),
              "5": ("tts_latency", -0.05), "6": ("tts_latency", 0.05), "7": ("speak_rate", -0.2), "8": ("speak_rate", 0.2)}
AGENT_MIN = dict(ttft=0.0, tok_rate=5.0, tts_latency=0.0, speak_rate=0.5)


class FakeAgent:
    """Timeline of a streaming LLM feeding a sentence-by-sentence TTS, with a fixed reply; no model and no audio.

    All times are seconds after the send. `lead` is how long the pipeline had already been running at that point.
    """

    def __init__(self, ttft=0.4, tok_rate=50.0, tts_latency=0.25, speak_rate=2.6, reply=0, lead=0.0):
        self.ttft, self.tok_rate, self.tts_latency, self.speak_rate = ttft, tok_rate, tts_latency, speak_rate
        self.reply, self.lead = reply, lead
        text = REPLIES[reply % len(REPLIES)]
        self.words = text.split()
        self.sentences = [x.strip() for x in re.findall(r"[^.!?]+[.!?]", text)]
        self.chunks = []                                     # per sentence: (words, ready for TTS, audio start, audio end)
        tokens, previous_end = 0.0, 0.0
        for sentence in self.sentences:
            n = len(sentence.split())
            tokens += n * 1.3                                # about 1.3 tokens per word
            ready = ttft + tokens / tok_rate
            start = max(ready + tts_latency - lead, previous_end, 0.0)
            previous_end = start + n / speak_rate
            self.chunks.append((n, ready - lead, start, previous_end))
        self.first_audio, self.end = self.chunks[0][2], self.chunks[-1][3]

    def variant(self, reply=None, lead=0.0, **settings):
        kw = dict(ttft=self.ttft, tok_rate=self.tok_rate, tts_latency=self.tts_latency, speak_rate=self.speak_rate)
        kw.update(settings)
        return FakeAgent(reply=self.reply if reply is None else reply, lead=lead, **kw)

    def spoken(self, dt):
        """words said aloud by `dt`"""
        total = 0
        for n, _, start, end in self.chunks:
            if dt < end:
                return total + (int((dt - start) * self.speak_rate) if dt > start else 0)
            total += n
        return total

    def playing(self, dt):
        return self.first_audio <= dt < self.end


def reply_lines(words, spoken, cut, width):
    """the reply wrapped to width: spoken words bright, the rest dim, with a marker where the user cut in"""
    lines, cur, used = [], [], 0
    for i, word in enumerate(words):
        marker = cut and i == spoken
        piece = (red("[you cut in here] ") if marker else "") + (green(word) if i < spoken else dim(word))
        length = len(word) + (18 if marker else 1)
        if used + length > width and cur:
            lines.append(" ".join(cur))
            cur, used = [], 0
        cur.append(piece)
        used += length
    if cur:
        lines.append(" ".join(cur))
    return lines


# ---- screen ----
HELP = """\
HELP   h or Esc to close

  Talk, then stop. When the turn model decides you are finished, the turn is SENT to a simulated agent.

YOU
  Your words: blue = normal, red = whispered; [600 ms] marks a pause.
  reply  how close the turn model is to letting the reply start, shown while you pause. The turn is sent early; the
         reply starts when the bar is full (a second estimate can release it sooner), 3 s at most.

AGENT   (simulated: no model, no sound; its lines sit under your turn)
  A send starts it: LLM first token, then tokens at a fixed rate; each finished sentence goes to the TTS.
  Speak again before it makes a sound and the send is cancelled and merged into your next turn.
  While it speaks, a backchannel ('mhm', 'yeah') is logged and it carries on; real speech lowers its volume,
  then cuts it off at that word.

TURN PRESETS   (p / P cycle)
  balanced       the default: sends early, starts the reply a little later
  instant, snappy, careful, patient
                 from the earliest sends and replies to the fewest cut-ins

WHISPER COLOUR   (w cycles)
  word       each word by its own score
  segment    each run of words by its smoothed label
  utterance  the whole turn by one label (the tag on the left is always the whole turn's)

KEYS
  h help    Left/Right earlier turns    Esc back to live    c clear    Ctrl+C quit
  1/2 first token -/+100 ms    3/4 tokens/s -/+10    5/6 TTS first audio -/+50 ms    7/8 words/s -/+0.2

LANGUAGE
  The ASR is multilingual; the heads were trained on English. --lang auto (or es, de, fr, ...) changes it.
""".splitlines()


@dataclass(eq=False)
class SentTurn:
    event: object                  # the Transcript
    act: dict                      # the turn head's dialogue-act reading at the send
    wait: float                    # seconds from the last voiced frame to the send
    agent: FakeAgent = None
    outcome: str = "running"       # "running" | "finished" | "cut" | "backchannel"
    cut_at: float = None           # seconds after the send at which the user cut in
    reaction: float = 0.0          # how long the user had been talking when the interrupt fired
    trim: int = 0                  # leading words already shown on an earlier, interrupted turn


class Screen:
    def __init__(self, V, profile, agent=None):
        self.V, self.agent = V, agent
        self.profile = profile
        self.granularity = "word"
        self.help = False
        self.width = min(shutil.get_terminal_size((80, 24)).columns, 100) - 1
        self.clear()

    def clear(self):
        self.words, self.turns = [], []                  # words of the open turn; sent turns
        self.view = None                                 # index of the earlier turn being inspected
        self.sends = self.cancels = self.merged = self.dropped = self.cuts = self.backchannels = 0
        self.running = self.run_agent = self.run_t0 = None   # the turn the agent is answering, its timeline and start
        self.released = True                             # False while a speculative reply waits for its commit
        self.interrupted = None                          # a cut-off turn whose words the next transcript may repeat
        self.sent_at = self.wait = self.act = None
        self.ducked = False
        self.pending_backchannel = self.pending_merge = False

    # ---- input ----
    def key(self, k, stream):
        if k in ("p", "P"):
            self.cycle_profile(stream, 1 if k == "p" else -1)
        elif k in ("c", "C"):
            self.clear()
            stream.tts_playing = False
        elif k in ("w", "W"):
            self.granularity = GRANS[(GRANS.index(self.granularity) + 1) % len(GRANS)]
        elif k in ("h", "H", "?"):
            self.help = not self.help
        elif k == "esc":
            if self.help:
                self.help = False
            else:
                self.view = None
        elif k in ("left", "[") and self.turns:
            self.view = len(self.turns) - 1 if self.view is None else max(self.view - 1, 0)
        elif k in ("right", "]") and self.view is not None:
            self.view = self.view + 1 if self.view + 1 < len(self.turns) else None
        elif k in AGENT_KEYS and self.agent is not None:
            name, step = AGENT_KEYS[k]
            value = round(max(getattr(self.agent, name) + step, AGENT_MIN[name]), 2)
            self.agent = self.agent.variant(**{name: value})

    def cycle_profile(self, stream, step):
        names = list(PRESETS)
        if self.profile not in names:                    # --threshold has no presets
            return
        self.profile = names[(names.index(self.profile) + step) % len(names)]
        stream.policy.set_preset(self.profile)           # changes the settings, keeps the state of the open turn

    # ---- runtime events ----
    def event(self, e, stream):
        V = self.V
        if isinstance(e, V.Word):
            self.words.append(e)
        elif isinstance(e, V.Send):
            self.on_send(e, stream)
        elif isinstance(e, V.Transcript):
            self.on_transcript(e)
        elif isinstance(e, V.Commit):
            self.on_commit(e)
        elif isinstance(e, V.Cancel):
            self.on_cancel(e, stream)
        elif isinstance(e, V.Interrupt):
            self.on_interrupt(e, stream)
        elif isinstance(e, (V.Duck, V.Unduck)):
            self.ducked = isinstance(e, V.Duck)

    def heard(self, t):
        """whether the current reply has made a sound by stream time t"""
        return self.run_t0 is not None and self.released and t - self.run_t0 >= self.run_agent.first_audio

    def cut_off(self, t, stream):
        turn = self.running
        turn.cut_at, turn.outcome, turn.reaction = t - self.run_t0, "cut", stream.voiced * FR
        self.cuts += 1
        self.interrupted = turn

    def on_send(self, e, stream):
        self.sent_at, self.act = e.t, e.act
        self.wait = max(e.t - (stream.last_voiced + 1) * FR, 0.0) if stream.last_voiced >= 0 else None
        likely = max(e.act, key=e.act.get) if e.act else None
        self.pending_backchannel = (likely == "backchannel" and self.run_t0 is not None and self.run_agent.playing(e.t - self.run_t0))
        if self.pending_backchannel:                     # said over the agent: it keeps talking
            self.backchannels += 1
            return
        self.sends += 1
        if self.running is not None and self.heard(e.t):
            self.cut_off(e.t, stream)
        self.pending_merge = bool(self.turns and self.running is self.turns[-1] and self.run_t0 is not None and not self.heard(e.t))
        if self.agent:                                   # work starts at the send; the reply is held until the commit
            self.run_agent = self.agent.variant((self.sends - 1) % len(REPLIES))
            self.run_t0, self.released = e.t, False

    def on_transcript(self, e):
        ids = {id(w) for w in e.words}
        self.words = [w for w in self.words if id(w) not in ids]
        if self.pending_backchannel:
            self.pending_backchannel = False
            self.turns.append(SentTurn(e, self.act, self.wait, outcome="backchannel"))
            return
        if self.pending_merge and self.turns:            # the earlier send was never heard: one turn
            previous = self.turns.pop().event
            e.words, e.text = previous.words + e.words, previous.text + " " + e.text
            self.merged += 1
        self.pending_merge = False
        turn = SentTurn(e, self.act, self.wait, self.run_agent)
        if self.interrupted in self.turns:
            earlier = [w.text for w in self.interrupted.event.words]
            if [w.text for w in e.words[:len(earlier)]] == earlier:
                turn.trim = len(earlier)
        self.interrupted = None
        self.running = turn
        self.turns.append(turn)

    def on_commit(self, e):
        if self.run_t0 is None or self.released:
            return
        self.run_agent = self.run_agent.variant(lead=e.t - self.run_t0)       # generated since the send, released now
        self.run_t0, self.released = e.t, True
        if self.running is not None:
            self.running.agent = self.run_agent

    def on_cancel(self, e, stream):
        if self.turns and self.running is self.turns[-1] and self.run_t0 is not None:
            if self.heard(e.t):
                self.cut_off(e.t, stream)
            else:                                        # nothing was said: the next transcript holds the whole turn
                self.turns.pop()
                self.merged += 1
                self.dropped += not e.committed
                if self.view is not None:
                    self.view = min(self.view, len(self.turns) - 1) if self.turns else None
        self.cancels += 1
        self.sent_at = self.run_t0 = self.running = None
        self.released = True
        stream.tts_playing = False

    def on_interrupt(self, e, stream):
        if self.running is not None and self.run_t0 is not None:
            self.running.cut_at, self.running.outcome, self.running.reaction = e.t - self.run_t0, "cut", stream.voiced * FR
        self.ducked = False
        self.sent_at = self.run_t0 = self.running = None
        stream.tts_playing = False
        self.cuts += 1

    # ---- drawing ----
    def agent_lines(self, turn, dt):
        agent = turn.agent
        if agent is None:
            return []
        indent = " " * 15
        head = indent + bold("agent") + dim(" (simulated) ")
        wait = turn.wait or 0.0
        first = head + dim(f"first audio {ms(wait + agent.first_audio)} after you stopped ({ms(wait)} wait + {ms(agent.first_audio)})")

        def body(text):
            return [indent + "       " + x for x in wrap(text, self.width - 22)]

        def said(n):
            return " ".join(green(w) for w in agent.words[:n])

        if turn.cut_at is not None:
            n = agent.spoken(turn.cut_at)
            text = said(n)
            if n < len(agent.words):
                how = f"; you started talking {ms(turn.reaction)} before the interrupt fired" if turn.reaction >= 0.04 else ""
                text += " " + red(f'[cut in at "{agent.words[n]}", after {ms(max(turn.cut_at - agent.first_audio, 0))} of agent speech{how}]')
            return [first] + body(text)
        if dt is not None:
            n = agent.spoken(dt)
            if dt < agent.first_audio or n == 0:
                return [head + dim("thinking... (no sound yet)")]
            return [first] + body(said(n) + (yellow(" [volume lowered: you are talking]") if self.ducked else dim(" ...")))
        if turn.outcome == "finished":
            return [first] + body(said(len(agent.words)))
        return [head + dim("(no reply)")]

    def turn_lines(self, turn, dt):
        e = turn.event
        colors = word_colors(e, self.granularity)
        text = wrap(spaced(e.words[turn.trim:], colors[turn.trim:]), self.width - 15)
        if turn.outcome == "backchannel":
            tag = dim("backchannel") + "  "
            note = ["you spoke over the agent; it did not interrupt it and went on"]
        else:
            tag = (red("whisper") if e.whisper is not None and e.whisper.label == "whispered" else heat(0.0, "normal ")) + " " * 6
            note = [sent_after(turn.wait)]
        lines = ["  " + tag + (text[0] if text else "")] + [" " * 15 + x for x in text[1:]] + [dim(" " * 15 + x) for x in note]
        return lines if turn.outcome == "backchannel" else lines + self.agent_lines(turn, dt)

    def detail(self, index):
        """one earlier turn, with its simulated reply under the current agent settings"""
        turn, w = self.turns[index], self.width
        rule = dim("-" * w)
        said = wrap(spaced(turn.event.words, word_colors(turn.event, self.granularity)), w - 12)
        reading = ""
        if turn.act:
            top = max(turn.act, key=turn.act.get)
            reading = f"; the turn head read the ending as {top.replace('_', ' ')} {turn.act[top]:.2f}"
        lines = [bold(f"TURN {index + 1} of {len(self.turns)}") + dim("      Left/Right: other turns   Esc: back to live   h: help   1-8: change the simulated agent"),
                 rule,
                 *["  " + (bold("you said  ") if i == 0 else " " * 10) + x for i, x in enumerate(said)],
                 "  " + bold("the send  ") + sent_after(turn.wait) + reading,
                 rule]
        if turn.outcome == "backchannel":
            return lines + [dim("  a backchannel: you spoke while the agent was talking, so it went on")]
        if self.agent is None or turn.agent is None:
            return lines + [dim("  the simulated agent is off (--no-agent)")]
        agent = self.agent.variant(turn.agent.reply, turn.agent.lead)
        lines += [bold("SIMULATED AGENT, THIS TURN") + dim("   re-run with the settings below; change them with keys 1-8"),
                  f"  LLM first token {ms(agent.ttft)}   {agent.tok_rate:g} tokens/s   TTS first audio {ms(agent.tts_latency)}   speech {agent.speak_rate:g} words/s",
                  ""]
        for i, (sentence, (_, ready, start, end)) in enumerate(zip(agent.sentences, agent.chunks), 1):
            lines.append(f"  sentence {i}  LLM done {ready * 1000:+.0f} ms  audio +{ms(start)} to +{ms(end)}   " + dim(sentence[:max(w - 62, 10)]))
        lines += ["", f"  first sound {ms(agent.first_audio)} after the send = " + bold(f"{ms((turn.wait or 0.0) + agent.first_audio)} after you stopped"), ""]
        cut = turn.cut_at is not None
        if cut:
            n = agent.spoken(turn.cut_at)
            lines.append(red(f"  you cut in {ms(turn.cut_at)} after the send") + dim(" (it had not started speaking)" if n == 0 else ""))
        else:
            n = len(agent.words)
            lines.append(green("  played in full") if turn.outcome == "finished" else dim("  you did not cut in (still playing, or the next send replaced it)"))
        lines += ["    " + x for x in reply_lines(agent.words, n, cut, w - 6)]
        if cut:
            lines.append(dim("    green = said before you cut in, dim = never said"))
        return lines

    def status(self, stream, t, progress):
        policy = stream.policy
        silence = (t - (stream.last_voiced + 1) * FR) if stream.last_voiced >= 0 else 0.0
        open_turn = self.words or stream.open_word
        if self.sent_at is not None and t - self.sent_at < 1.6 and self.wait is not None:
            lead = self.run_agent.lead if self.run_agent is not None else 0.0
            return green(f"SENT, {ms(self.wait)} after you stopped" + (f": the agent has been working since your last word ({ms(lead)} ago)" if lead > 0.05 else ""))
        if stream.last_voiced < 0 and not open_turn:
            return dim("waiting for you to speak")
        if stream.vad_prob[0] > 0.5 or policy.silence_s == 0:
            return cyan("you are talking")
        if policy.sent:
            if progress < 1.0 and silence < 3.0:
                return yellow(f"paused {ms(silence)}, sent to the agent; not sure you are done yet: reply held, 3 s at most")
            return dim("already sent: waiting for you to speak again")
        if not open_turn:
            return dim("heard a sound but no words: nothing to send")
        return yellow(f"paused {ms(silence)}, not sent yet: waiting, 3 s at most")

    def footer(self, stream, lag):
        w = self.width
        counts = (f"{self.sends} LLM calls, {self.dropped} dropped silently before the commit, {self.cuts} talk-overs, "
                  f"{self.cancels - self.dropped} other cancels ({self.merged} merged), {self.backchannels} backchannels")
        lines = [dim("-" * w),
                 dim(counts) + (yellow(f"   running {ms(lag)} behind") if lag > 1.0 else ""),
                 bold("TURN MODEL") + dim("  (real) ") + bold(self.profile) + dim((" (p)" if self.profile in PRESETS else "") + "  3 s max  word colour: ") + bold(self.granularity) + dim(" (w)")]
        if self.agent:
            lines += [bold("SIMULATED PIPELINE") + dim("  (simulated) starts at the send, reply held until the commit"),
                      "  " + dim("LLM  first token ") + bold(ms(self.agent.ttft)) + dim("   writes ") + bold(f"{self.agent.tok_rate:g} tokens/s") + dim("      keys 1/2 and 3/4"),
                      "  " + dim("TTS  first audio ") + bold(ms(self.agent.tts_latency)) + dim("   speaks ") + bold(f"{self.agent.speak_rate:g} words/s") + dim("      keys 5/6 and 7/8")]
        else:
            lines.append(dim("simulated pipeline: off"))
        return lines + [dim("h help · Left/Right: earlier turns · Esc: live · c: clear · Ctrl+C: quit")]

    def draw(self, stream, lag):
        if self.help:
            emit([bold(x) if x[:1].isupper() else x for x in HELP], 110)
            return
        if self.view is not None and self.view < len(self.turns):
            emit(self.detail(self.view), self.width)
            return
        t = stream.t * FR
        self.drop_unheard()
        dt = t - self.run_t0 if self.run_t0 is not None else None
        if dt is not None and dt >= self.run_agent.end:             # the whole reply has been spoken
            if self.running is not None:
                self.running.outcome, self.running = "finished", None
            self.run_t0 = dt = None
        stream.tts_playing = dt is not None and self.run_agent.playing(dt)

        policy = stream.policy
        ready = 1.0 - (stream.risk[-1] if stream.risk else 1.0)
        point = getattr(policy, "reply_threshold", None) or policy.eot_threshold
        progress = min(ready / point, 1.0)                                           # towards the point where the reply starts
        self.words = [x for x in self.words if any(x is w for w, _ in stream.utt)]       # drop words the runtime discarded
        said = [heat(whisper_heat(x.whisper), x.text) for x in self.words]
        if stream.open_word:
            said.append(dim(stream.open_word + "_"))
        said = wrap(" ".join(said), self.width - 8)
        if len(said) > 3:
            said = [dim("... earlier words of this turn ...")] + said[-2:]
        if (self.words or stream.open_word or policy.sent) and policy.silence_s >= 0.24:
            meter = dim("reply ") + f"[{bar(progress, 20, 1.0)}] {progress:.0%}"
        else:
            meter = dim("reply: shown while you pause")
        rule = dim("-" * self.width)
        lines = [bold("VesperASR") + dim("   talk, pause, try a whisper"), rule,
                 bold("YOU    ") + dim("word colour: ") + heat(0.0, "blue = normal") + dim("  ") + heat(1.0, "red = whispered"),
                 *["       " + x for x in (said or [dim("...")])],
                 "       " + self.status(stream, t, progress),
                 "       " + meter,
                 rule,
                 bold("CONVERSATION") + dim("   you, and the simulated agent under each of your turns"),
                 dim("  talk over the agent: a backchannel is logged and it keeps talking; real speech lowers its volume, then cuts it off"),
                 dim("  voice        what you said [pauses] / when it was sent / what the agent said")]
        room = max(shutil.get_terminal_size((80, 24)).lines - len(lines) - 8, 4)
        blocks = []
        for turn in reversed(self.turns):                           # as many of the newest turns as fit
            block = self.turn_lines(turn, dt if turn is self.running else None)
            if blocks and sum(map(len, blocks)) + len(block) > room - 1:
                break
            blocks.append(block)
        for block in reversed(blocks):
            lines += block
        if len(blocks) < len(self.turns):
            lines.append(dim(f"  ({len(self.turns) - len(blocks)} earlier turns: press Left)"))
        if not self.turns:
            lines.append(dim("  nothing yet"))
        footer = self.footer(stream, lag)
        emit(lines + footer, self.width, len(footer))

    def drop_unheard(self):
        """remove turns whose reply was replaced or cut before a word of it was said"""
        def unheard(turn):
            if turn.agent is None:
                return False
            if turn.cut_at is not None:
                return turn.agent.spoken(turn.cut_at) == 0
            return turn.outcome == "running" and turn is not self.running

        keep = [x for x in self.turns if not unheard(x)]
        if len(keep) != len(self.turns):
            self.merged += len(self.turns) - len(keep)
            self.turns = keep
            if self.view is not None:
                self.view = min(self.view, len(keep) - 1) if keep else None


# ---- input and main loop ----
def start_keys(keys):
    """read key presses on a thread into a queue: characters, 'left', 'right', 'esc'. Returns the terminal state to restore (POSIX)"""
    if not sys.stdin or not sys.stdin.isatty():
        return None
    old = None
    if os.name != "nt":
        import select
        import termios
        import tty
        old = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno())

    def read_windows():
        import msvcrt
        while True:
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                ch = {"K": "left", "M": "right"}.get(msvcrt.getwch(), "")
            elif ch == "\x1b":
                ch = "esc"
            elif ch == "\x03":
                ch = "ctrl-c"
            if ch:
                keys.put(ch)

    def read_posix():
        while True:
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                if select.select([sys.stdin], [], [], 0.03)[0]:
                    ch = {"[D": "left", "[C": "right"}.get(sys.stdin.read(2), "")
                else:
                    ch = "esc"
            if ch:
                keys.put(ch)

    threading.Thread(target=read_windows if os.name == "nt" else read_posix, daemon=True).start()
    return old


def open_mic(device, blocks):
    """start capture at 16 kHz, or at the device's own rate with linear resampling"""
    import sounddevice as sd
    error = None
    for rate in (16000, None):                               # None: the device's default rate
        try:
            rate = rate or int(sd.query_devices(device, "input")["default_samplerate"])

            def callback(x, frames, when, status, rate=rate):
                y = x[:, 0].astype(np.float32)
                if rate != 16000:
                    y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * 16000 / rate)), np.arange(len(y)), y).astype(np.float32)
                blocks.put(y)
            mic = sd.InputStream(samplerate=rate, channels=1, dtype="float32", device=device, blocksize=int(rate * BLOCK_S), callback=callback)
            mic.start()
            return mic
        except Exception as e:
            error = e
    raise SystemExit(f"could not open the microphone: {error}\nList devices with --list-devices, pick one with --device N, or use --wav FILE.")


def at_least(low):
    def number(text):
        x = float(text)
        if not low <= x < float("inf"):
            raise argparse.ArgumentTypeError(f"must be {low:g} or more")
        return x
    return number


def probability(text):
    x = float(text)
    if not 0.0 < x < 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return x


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="VesperASR live demo (the LLM and TTS are simulated).")
    ap.add_argument("models", nargs="?", default="models", help="folder holding the release files (default: models)")
    ap.add_argument("--wav", help="read a 16 kHz recording instead of the microphone")
    ap.add_argument("--fast", action="store_true", help="with --wav: do not pace to real time")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--preset", choices=PRESETS, default="balanced", help="how eager to send and reply (default: balanced)")
    how.add_argument("--threshold", type=probability, help="hold or complete at this end-of-turn probability instead of a preset")
    ap.add_argument("--lang", default="en-US", help="ASR language (default: en-US)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--gpu", action="store_true", help="force the GPU (default: used if torch sees one)")
    where.add_argument("--cpu", action="store_true", help="force the CPU")
    ap.add_argument("--device", type=int, help="microphone index")
    ap.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    ap.add_argument("--no-agent", action="store_true", help="turn the simulated agent off")
    ap.add_argument("--ttft", type=at_least(0), default=400, help="simulated LLM first token, ms")
    ap.add_argument("--tok-rate", type=at_least(5), default=50, help="simulated LLM tokens per second")
    ap.add_argument("--tts-latency", type=at_least(0), default=250, help="simulated TTS first audio, ms")
    ap.add_argument("--speak-rate", type=at_least(0.5), default=2.6, help="simulated speech, words per second")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    if not any(Path(args.models).rglob("decoder.int8.onnx")):
        raise SystemExit(f"no model files in '{args.models}'. Download them with\n  python get_models.py {args.models}   (add --cpu without an NVIDIA GPU)\nthen: python demo.py {args.models}")
    if args.wav:
        import soundfile as sf
        if not Path(args.wav).is_file():
            raise SystemExit(f"{args.wav}: no such file")
        audio, rate = sf.read(args.wav, dtype="float32", always_2d=True)
        if rate != 16000:
            raise SystemExit(f"{args.wav} is {rate} Hz: the demo needs 16 kHz")

    print("loading the models ...", flush=True)
    import vesperasr as V
    profile = args.preset if args.threshold is None else f"threshold {args.threshold:g}"
    whisper = any(Path(args.models).rglob("vespervocalization_int8.pt"))    # optional (get_models.py --no-whisper): words then stay blue
    try:
        runtime = V.VesperASR(args.models, device="cuda" if args.gpu else "cpu" if args.cpu else "auto", lang=args.lang, vocalization=whisper)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    turn = {} if args.threshold is None else dict(policy="threshold", eot_threshold=args.threshold)
    stream = runtime.stream(args.preset, standby=4.0, duck=True, **turn)

    blocks, keys = queue.Queue(), queue.Queue()
    if args.wav:
        mic = None
        step = int(16000 * BLOCK_S)
        source = (audio[i:i + step, 0] for i in range(0, len(audio), step))
    else:
        mic = open_mic(args.device, blocks)
    agent = None if args.no_agent else FakeAgent(args.ttft / 1000, args.tok_rate, args.tts_latency / 1000, args.speak_rate)
    screen = Screen(V, profile, agent)
    enable_ansi()
    terminal = start_keys(keys)
    start, fed = time.time(), 0.0
    sys.stdout.write("\033[?25l\033[2J")
    try:
        while True:
            if args.wav:
                x = next(source, None)
                if x is None:
                    break
                if not args.fast:
                    time.sleep(max(0.0, fed - (time.time() - start)))
            else:
                x = blocks.get()
                while not blocks.empty():                    # when behind, take everything queued as one block
                    x = np.concatenate([x, blocks.get()])
            fed += len(x) / 16000
            while not keys.empty():
                k = keys.get()
                if k == "ctrl-c":
                    raise KeyboardInterrupt
                screen.key(k, stream)
            for e in stream.push(x):
                screen.event(e, stream)
            screen.draw(stream, 0.0 if args.wav else time.time() - start - fed)
        for e in stream.finish():
            screen.event(e, stream)
        screen.draw(stream, 0.0)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\n")
        if terminal is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, terminal)
        if mic:
            mic.stop()


if __name__ == "__main__":
    main()
