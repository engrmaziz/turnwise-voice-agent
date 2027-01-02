"""One phone call over the public WebSocket, in real time, with a synthetic voice."""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

from evals.spoken.caller import Caller
from evals.spoken.channel import Line
from pipeline.audio.format import resample_mono_pcm16
from server.transport import AudioHello, MsgType, encode_ack, encode_close, encode_hello, encode_pcm

RATE = 16000
FRAME = 320
FRAME_S = FRAME / RATE
# A person answers about this long after the other side stops.
THINK_S = 0.35
# Quiet for this long after a caption means the agent has finished.
AGENT_DONE_S = 0.35
# Where people stop to think: after a comma, and before the day or the time.
_BREATH = re.compile(r"(?<=,) | (?=(?:on|at) )")


class Voice(Protocol):
    def speak(self, text: str, speaker: int) -> bytes: ...


class PiperCaller:
    """LibriTTS-R voice: hundreds of speakers in one model, CC BY 4.0."""

    def __init__(self, path: Path) -> None:
        from piper import PiperVoice

        self._voice = PiperVoice.load(str(path), config_path=f"{path}.json", use_cuda=False)
        self._cache: dict[tuple[str, int], bytes] = {}

    def speak(self, text: str, speaker: int) -> bytes:
        from piper import SynthesisConfig

        key = (text, speaker)
        if key not in self._cache:
            chunks = list(self._voice.synthesize(text, SynthesisConfig(speaker_id=speaker)))
            raw = b"".join(chunk.audio_int16_bytes for chunk in chunks)
            self._cache[key] = resample_mono_pcm16(raw, chunks[0].sample_rate, RATE)
        return self._cache[key]


@dataclass(slots=True)
class Turn:
    who: str
    text: str
    at_s: float


@dataclass(slots=True)
class CallResult:
    turns: list[Turn] = field(default_factory=list)
    # Caller's last sound to the agent's first, one per answered turn.
    response_ms: list[float] = field(default_factory=list)
    # Caller's first sound over the agent to the agent's audio being cut.
    interrupt_ms: list[float] = field(default_factory=list)
    duration_s: float = 0.0
    close_code: int = 0
    corrections: int = 0
    # The agent began a reply while the caller was still in the middle of a sentence.
    talked_over: int = 0


class SpokenCall:
    """Sends one mic frame every 20 ms, silence included, like a real microphone."""

    def __init__(
        self,
        *,
        url: str,
        token: str,
        session_id: str,
        caller: Caller,
        voice: Voice,
        speaker: int,
        snr_db: float | None = None,
        interrupt_greeting: bool = False,
        pause_ms: int = 0,
        line: Line | None = None,
        limit_s: float = 180.0,
    ) -> None:
        self._url = url
        self._token = token
        self._session_id = session_id
        self._caller = caller
        self._voice = voice
        self._speaker = speaker
        self._snr_db = snr_db
        self._interrupt = interrupt_greeting
        self._pause = bytes(FRAME * 2 * (pause_ms // 20))
        self._limit_s = limit_s
        # Without a line the caller sits at a clean microphone, plus any ``snr_db`` noise.
        self._line = line
        self._mic: deque[bytes] = deque()
        # Echo still to come after the last word. The caller is no longer speaking.
        self._tail: deque[bytes] = deque()
        self._noise = random.Random(session_id)
        self._noise_rms = 0.0
        self._pending: list[str] = []
        self._agent_until = 0.0
        self._voice_ended = 0.0
        self._voice_began = 0.0
        self._waiting = False
        # Audio has arrived since the last caption. The words come first.
        self._sounding = False
        self.result = CallResult()

    async def run(self) -> CallResult:
        started = time.monotonic()
        async with websockets.connect(self._url, max_size=2**20) as socket:
            hello = AudioHello(
                session_id=self._session_id,
                sample_rate_hz=self._line.rate if self._line else RATE,
                frame_samples=self._line.frame if self._line else FRAME,
                aec=True,
                ns=True,
                token=self._token,
            )
            await socket.send(encode_hello(hello))
            tasks = [
                asyncio.create_task(self._listen(socket, started)),
                asyncio.create_task(self._microphone(socket)),
                asyncio.create_task(self._think(started)),
            ]
            try:
                await asyncio.wait_for(tasks[0], timeout=self._limit_s)
            except TimeoutError:
                with contextlib.suppress(ConnectionClosed):
                    await socket.send(encode_close())
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            self.result.close_code = socket.close_code or 0
        self.result.duration_s = time.monotonic() - started
        self.result.corrections = self._caller.corrections
        return self.result

    async def _listen(self, socket: websockets.ClientConnection, started: float) -> None:
        with contextlib.suppress(ConnectionClosed):
            async for data in socket:
                if not isinstance(data, bytes):
                    continue
                now = time.monotonic()
                if data[0] == MsgType.PCM:
                    self._sounding = bool(self._pending)
                    self._hear(now)
                    # Play it as a speaker would: one frame after another.
                    self._agent_until = max(self._agent_until, now) + FRAME_S
                    index = int.from_bytes(data[1:5], "little")
                    delay = self._agent_until - FRAME_S - now
                    asyncio.get_running_loop().call_later(max(0.0, delay), self._ack, socket, index)
                elif data[0] == MsgType.FLUSH:
                    self._agent_until = now
                    self._pending.clear()
                    if self._voice_began:
                        self.result.interrupt_ms.append((now - self._voice_began) * 1000.0)
                        self._voice_began = 0.0
                elif data[0] == MsgType.INFO:
                    info = json.loads(data[5:])
                    if info.get("kind") == "caption":
                        self.result.turns.append(Turn(info["who"], info["text"], now - started))
                        if info["who"] == "agent":
                            self._pending.append(info["text"])
                            self.result.talked_over += bool(self._mic)

    def _hear(self, now: float) -> None:
        if self._waiting:
            self._waiting = False
            self.result.response_ms.append((now - self._voice_ended) * 1000.0)

    def _ack(self, socket: websockets.ClientConnection, index: int) -> None:
        async def send() -> None:
            with contextlib.suppress(ConnectionClosed):
                await socket.send(encode_ack(index))

        task = asyncio.ensure_future(send())
        task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)

    async def _microphone(self, socket: websockets.ClientConnection) -> None:
        index = 0
        due = time.monotonic()
        with contextlib.suppress(ConnectionClosed):
            while True:
                speech = self._mic.popleft() if self._mic else b""
                if speech and not self._mic:
                    self._voice_ended = time.monotonic() + FRAME_S
                    self._waiting = True
                await socket.send(encode_pcm(index, self._sound(speech)))
                index += 1
                due += FRAME_S
                await asyncio.sleep(max(0.0, due - time.monotonic()))

    def _sound(self, speech: bytes) -> bytes:
        if self._line is None:
            return self._mix(speech)
        return speech or (self._tail.popleft() if self._tail else self._line.silence())

    def _mix(self, speech: bytes) -> bytes:
        clean = np.frombuffer(speech or bytes(FRAME * 2), dtype=np.int16).astype(np.float64)
        # Never digital silence: a real microphone always has a floor.
        level = max(self._noise_rms, 12.0)
        rng = np.random.default_rng(self._noise.getrandbits(32))
        mixed = clean + rng.normal(0.0, level, FRAME)
        return np.clip(mixed, -32768, 32767).astype("<i2").tobytes()

    async def _think(self, started: float) -> None:
        if self._interrupt:
            while not self.result.turns or self._agent_until == 0.0:
                await asyncio.sleep(0.02)
            await asyncio.sleep(1.2)
            self._voice_began = time.monotonic()
            await self._speak(self._caller.reply("How can I help you?"), started)
            self._voice_began = 0.0
        while True:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            done = self._sounding and now >= self._agent_until + AGENT_DONE_S
            if not self._pending or self._mic or not done:
                continue
            heard, self._pending = " ".join(self._pending), []
            self._sounding = False
            await asyncio.sleep(max(0.0, THINK_S - AGENT_DONE_S))
            answer = self._caller.reply(heard)
            if answer is not None:
                await self._speak(answer, started)

    def _say(self, text: str) -> bytes:
        """The sentence as sound, with a pause at each breath when asked for."""
        parts = _BREATH.split(text) if self._pause else [text]
        return self._pause.join(_trim(self._voice.speak(part, self._speaker)) for part in parts)

    async def _speak(self, text: str | None, started: float) -> None:
        if text is None:
            return
        pcm = await asyncio.to_thread(self._say, text)
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
        if self._snr_db is not None and not self._noise_rms:
            rms = math.sqrt(float(np.mean(samples**2)) or 1.0)
            self._noise_rms = rms / 10 ** (self._snr_db / 20.0)
        size = FRAME * 2
        frames = [pcm[at : at + size].ljust(size, b"\x00") for at in range(0, len(pcm), size)]
        if self._line is not None:
            frames, tail = await asyncio.to_thread(self._line.carry, pcm)
            self._line.join(frames, tail, self._tail[0] if self._tail else None)
            self._tail = deque(tail)
        self.result.turns.append(Turn("said", text, time.monotonic() - started))
        self._mic.extend(frames)
        while self._mic:
            await asyncio.sleep(FRAME_S)


def _trim(pcm: bytes, floor: int = 300) -> bytes:
    """Cut the synthesizer's own lead and tail silence, so latency is measured from sound."""
    samples = np.abs(np.frombuffer(pcm, dtype=np.int16).astype(np.int32))
    loud = np.nonzero(samples > floor)[0]
    if loud.size == 0:
        return pcm
    first, last = int(loud[0]), int(loud[-1]) + 1
    return pcm[first * 2 : last * 2]
