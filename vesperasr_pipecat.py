"""VesperASR as a Pipecat speech-to-text service that also decides the user's turn (tested with pipecat-ai 1.18).

    from vesperasr import VesperASR
    from vesperasr_pipecat import VesperASRSTTService

    rt = VesperASR("models")                  # load once, share between calls
    stt = VesperASRSTTService(rt)             # one per call
    pipeline = Pipeline([transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator])

The service tells Pipecat when the user's turn starts and ends, and recommends Pipecat's external turn strategies, so the pipeline
needs no VAD-based turn strategy or Smart Turn. What it reports:

  turn end         VesperASR's Commit: the final TranscriptionFrame, then a proposed stop. Its `result` is the VesperASR
                   `Transcript`, whisper reading included (`frame.result.whisper.label`).
  early reply      enable_eager_end_of_turn=True: VesperASR's Send as an EagerTranscriptionFrame, so the LLM can start before the
                   Commit, and its Cancel withdraws it. Off by default, as in Pipecat: every withdrawn send costs an LLM call.
  barge-in         while the bot speaks, VesperASR's Interrupt starts the user's turn, which interrupts the bot. A turn that ends
                   while the bot is still speaking and reads as a backchannel ("mm-hm") is dropped; any other one interrupts it.
  hold / complete  policy="threshold": the turn ends where the end-of-turn probability reaches eot_threshold (README, "Hold or
                   complete").

The bot's speaking state comes from Pipecat's BotStarted/StoppedSpeakingFrame. Pipecat resamples the input to 16 kHz; it must be mono.
"""
import asyncio
from collections.abc import AsyncGenerator

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    CancelWorkerFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    STTMetadataFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.turns.eager_end_of_turn_mixin import EagerEndOfTurnSTTServiceMixin
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601

from vesperasr import Cancel, Commit, Interrupt, Send, Transcript, VesperASR, Word

SAMPLE_RATE = 16000
MIN_PUSH_BYTES = 2 * 1280   # 80 ms of 16-bit audio, one encoder chunk: smaller pushes cost more than they save. While a push runs,
                            # audio collects, so pushes grow when the machine falls behind and shrink again when it catches up


class VesperASRSTTService(EagerEndOfTurnSTTServiceMixin, STTService):
    """One conversation on a loaded `VesperASR` runtime, as a Pipecat STT service with its own turn detection."""

    def __init__(
        self,
        runtime: VesperASR,
        *,
        preset: str = "balanced",
        policy: str = "adaptive",
        eot_threshold: float | None = None,
        enable_eager_end_of_turn: bool = False,
        punctuated: bool = False,
        stream_options: dict | None = None,
        **kwargs,
    ):
        """Args:
            runtime: a loaded VesperASR; one runtime can serve many services.
            preset: eagerness of the adaptive policy: instant / snappy / balanced / careful / patient.
            policy: "adaptive" (default) or "threshold" (hold / complete at eot_threshold; presets do not apply).
            eot_threshold: the end-of-turn probability that completes a turn with policy="threshold" (default: the runtime's).
            enable_eager_end_of_turn: report VesperASR's Send as an eager end of turn (see the module docstring).
            punctuated: transcripts with the punctuation the model wrote (`Word.punctuated`: "we're", "yourself?") instead of letters and digits
                only. Turn decisions are the same either way.
            stream_options: further keywords for `VesperASR.stream`, e.g. {"fast_margin": 0.16}.
            **kwargs: passed to Pipecat's STTService.
        """
        super().__init__(
            enable_eager_end_of_turn=enable_eager_end_of_turn,
            sample_rate=SAMPLE_RATE,
            settings=STTSettings(model="VesperASR", language=Language.EN),
            **kwargs,
        )
        self._runtime = runtime
        self._written = "punctuated" if punctuated else "text"
        self._stream_args = dict(stream_options or {}, preset=preset, policy=policy, eot_threshold=eot_threshold)
        runtime.stream(**self._stream_args)          # raise here, at construction, on bad settings
        self._stream = None
        self._audio = bytearray()
        self._audio_ready = asyncio.Event()
        self._closing = False
        self._worker = None
        self._bot_speaking = False
        self._final_end = -1.0                       # stream time where the last final transcript's words end
        self._warned_channels = False
        self._reset_turn()

    def _reset_turn(self):
        self._turn_open = False                      # a user turn has been proposed and not yet stopped
        self._words = []                             # the open turn's words, for interim transcripts
        self._transcript = None                      # the Transcript of the latest send
        self._backchannel = False                    # the latest send was a backchannel over the bot: it is dropped

    @property
    def supports_ttfs(self) -> bool:
        return False                                 # the service ends turns itself: no VAD stop to time a final transcript from

    def language_to_service_language(self, language: Language) -> str | None:
        return "en"

    def service_metadata_frame(self) -> STTMetadataFrame:
        frame = super().service_metadata_frame()
        frame.user_turn_strategies = self.eager_user_turn_strategies(enable_interruptions=True) or ExternalUserTurnStrategies(enable_interruptions=True)
        return frame

    async def start(self, frame: StartFrame):
        await super().start(frame)
        try:
            self._stream = self._runtime.stream(**self._stream_args)
        except Exception as e:
            await self._fail("could not open a stream", e)
            return
        self._stream.tts_playing = self._bot_speaking
        self._worker = self.create_task(self._run())

    async def _fail(self, what, e):
        """report a runtime failure upstream, stop taking audio and cancel the pipeline"""
        self._stream = None
        self._audio.clear()
        await self.push_error(f"{self}: VesperASR {what}: {type(e).__name__}: {e}", exception=e, force_treat_as_permanent=True)
        await self.push_frame(CancelWorkerFrame(), FrameDirection.UPSTREAM)

    async def stop(self, frame: EndFrame):
        """the call ended normally: push the audio still queued, then end the user's turn with what they said last"""
        if self._worker:
            self._closing = True
            self._audio_ready.set()
            await self._worker                       # let a running push finish: the stream takes one push at a time
            self._worker = None
        if self._stream is not None:
            stream, self._stream = self._stream, None
            try:
                if len(self._audio) >= 2:
                    await self._handle(await asyncio.to_thread(stream.push, self._take_audio()))
                await self._handle(await asyncio.to_thread(stream.finish))
            except Exception as e:                   # the call is ending anyway: report it and let Pipecat stop
                await self.push_error(f"{self}: VesperASR failed at the end of the call: {type(e).__name__}: {e}", exception=e)
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        if self._worker:
            await self.cancel_task(self._worker)     # a push already running ends in its thread; its events are dropped
            self._worker = None
        self._stream = None
        await super().cancel(frame)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, BotStartedSpeakingFrame | BotStoppedSpeakingFrame):
            self._bot_speaking = isinstance(frame, BotStartedSpeakingFrame)
            if self._stream is not None:
                self._stream.tts_playing = self._bot_speaking
        elif isinstance(frame, InputAudioRawFrame) and frame.num_channels != 1:
            if not self._warned_channels:
                logger.error(f"{self}: VesperASR needs mono audio, got {frame.num_channels} channels: set the transport's audio_in_channels to 1")
                self._warned_channels = True
            await self.push_frame(frame, direction)
            return
        await super().process_frame(frame, direction)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """queue the audio for the worker; the frames come from the worker as the runtime produces events"""
        if self._stream is None:                     # not started, or failed: nothing will read it
            yield None
            return
        self._audio += audio
        if len(self._audio) >= MIN_PUSH_BYTES:
            self._audio_ready.set()
        yield None

    def _take_audio(self):
        n = len(self._audio) & ~1                    # whole 16-bit samples; an odd byte waits for its pair
        x = np.frombuffer(bytes(self._audio[:n]), np.int16)
        del self._audio[:n]
        return x

    async def _run(self):
        """push the queued audio through the runtime off the event loop, one push at a time, in order"""
        while True:
            await self._audio_ready.wait()
            self._audio_ready.clear()
            if self._closing:
                return
            try:
                await self._handle(await asyncio.to_thread(self._stream.push, self._take_audio()))
            except Exception as e:
                await self._fail("failed", e)
                return
            if len(self._audio) >= MIN_PUSH_BYTES:
                self._audio_ready.set()

    async def _handle(self, events):
        for i, e in enumerate(events):
            if isinstance(e, Word):
                await self._on_word(e)
            elif isinstance(e, Send):
                await self._on_send(e)
            elif isinstance(e, Transcript):
                committed = i + 1 < len(events) and isinstance(events[i + 1], Commit)
                await self._on_transcript(e, committed)
            elif isinstance(e, Commit):
                await self._on_commit()
            elif isinstance(e, Cancel):
                await self._on_cancel(e)
            elif isinstance(e, Interrupt):
                await self._start_turn()

    async def _start_turn(self):
        if not self._turn_open:
            self._turn_open = True
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)

    async def _on_word(self, w):
        if w.end <= self._final_end:                 # already in a final transcript
            return
        self._words.append(w)
        if not self._turn_open and self._bot_speaking:   # over the bot only an Interrupt or a send that is not a backchannel opens the turn
            return
        await self._start_turn()
        await self.push_frame(InterimTranscriptionFrame(self._join(self._words), self._user_id, time_now_iso8601(), Language.EN))

    async def _on_send(self, e):
        likely = max(e.act, key=e.act.get) if e.act else None
        self._backchannel = self._bot_speaking and not self._turn_open and likely == "backchannel"
        if not self._backchannel:
            await self._start_turn()

    async def _on_transcript(self, e, committed):
        self._transcript = e
        if self._backchannel or committed:           # a send committed at once goes out as the final transcript only
            return
        text = self._new_text(e)
        if text:
            await self._push_eager_end_of_turn(text, user_id=self._user_id, language=Language.EN, result=e)

    def _join(self, words):
        return " ".join(getattr(w, self._written) for w in words)

    def _new_text(self, e):
        return self._join(w for w in e.words if w.end > self._final_end)

    async def _on_commit(self):
        e = self._transcript
        if e is not None and not self._backchannel:
            text = self._new_text(e)
            self._clear_eager_end_of_turn()
            if text:
                await self.push_frame(TranscriptionFrame(text, self._user_id, time_now_iso8601(), Language.EN, result=e, finalized=True))
        if e is not None and e.words:                # a dropped backchannel's words too: a later merged transcript must not bring them back
            self._final_end = max(self._final_end, max(w.end for w in e.words))
        if self._turn_open:
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
        self._reset_turn()

    async def _on_cancel(self, e):
        if self._backchannel:
            self._backchannel = False
        elif not e.committed:
            await self._cancel_eager_end_of_turn()
        if e.committed:                              # the user went on after the turn was closed: a new turn, which interrupts the reply
            if not self._bot_speaking:
                await self._start_turn()
