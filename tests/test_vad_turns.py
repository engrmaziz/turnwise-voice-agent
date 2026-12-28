"""What the VAD stage does between turns, during agent speech, and in long silence."""

import asyncio
import wave
from pathlib import Path

import pytest

from models.vad_pool import VadPool
from pipeline.audio.format import resample_mono_pcm16
from pipeline.event import Event, EventKind
from pipeline.stages.vad import VadHandler
from tests.conftest import Harness
from tests.ws_helpers import tone_pcm

_SILENCE = b"\x00\x00" * 320
_ONNX = Path("models/weights/silero_vad.onnx")
_SPEECH_WAV = Path("docs/results/bench/fixtures/north_wind.wav")


class Mic:
    def __init__(self, harness: Harness, engine: VadPool | None = None, **settings: int) -> None:
        self.seen: list[Event] = []
        self.session = harness.session
        self.frame = 0
        self.handler = VadHandler(
            session=harness.session,
            settings=harness.settings.model_copy(update=settings),
            engine=engine or VadPool.unavailable(timeout_ms=30),
            metrics=harness.metrics,
            forward=self._forward,
        )

    async def _forward(self, event: Event) -> None:
        self.seen.append(event)

    async def feed(self, pcm: bytes, frames: int = 1) -> None:
        for _ in range(frames):
            self.session.put_pcm(self.frame, pcm)
            await self.handler(self.session.create_event(EventKind.AUDIO, frame_index=self.frame))
            self.frame += 1

    def kinds(self) -> list[EventKind]:
        return [event.kind for event in self.seen]


async def test_a_turn_end_closes_the_microphone_gate(harness: Harness) -> None:
    mic = Mic(harness)
    await mic.feed(tone_pcm(0), 20)
    assert mic.handler.speech_starts == 1
    await mic.handler(harness.session.create_event(EventKind.TURN_END, {"reason": "endpoint"}))
    mic.seen.clear()
    await mic.feed(_SILENCE, 100)
    assert mic.seen == []
    await mic.feed(tone_pcm(0), 20)
    assert mic.handler.speech_starts == 2
    assert mic.seen[0].payload["speech_start"] == 1


async def test_frames_say_whether_the_vad_hears_speech(harness: Harness) -> None:
    mic = Mic(harness)
    await mic.feed(tone_pcm(0), 12)
    await mic.feed(_SILENCE, 2)
    assert [event.payload["speech"] for event in mic.seen[-3:]] == [1, 0, 0]


async def test_a_quiet_caller_is_asked_again(harness: Harness) -> None:
    mic = Mic(harness, no_input_ms=200)
    await mic.feed(_SILENCE, 20)
    assert mic.kinds() == [EventKind.NO_INPUT, EventKind.NO_INPUT]
    assert [event.payload["streak"] for event in mic.seen] == [1, 2]
    await mic.feed(tone_pcm(0), 12)
    await mic.handler(harness.session.create_event(EventKind.TURN_END, {"reason": "endpoint"}))
    mic.seen.clear()
    await mic.feed(_SILENCE, 10)
    assert [event.payload.get("streak") for event in mic.seen] == [1]


async def test_the_quiet_timer_waits_while_the_agent_talks(harness: Harness) -> None:
    mic = Mic(harness, no_input_ms=200)
    speaking = asyncio.create_task(asyncio.sleep(60))
    harness.session.track_speaking(speaking)
    await mic.feed(_SILENCE, 30)
    speaking.cancel()
    assert mic.seen == []


async def test_without_echo_cancellation_the_agent_does_not_hear_itself(harness: Harness) -> None:
    harness.session.barge_in_enabled = False
    mic = Mic(harness)
    speaking = asyncio.create_task(asyncio.sleep(60))
    harness.session.track_speaking(speaking)
    await mic.feed(tone_pcm(0), 30)
    assert mic.handler.speech_starts == 0
    speaking.cancel()
    await asyncio.gather(speaking, return_exceptions=True)
    await mic.feed(tone_pcm(0), 12)
    assert mic.handler.speech_starts == 1


async def test_a_long_call_keeps_a_bounded_frame_store(harness: Harness) -> None:
    for index in range(5000):
        harness.session.put_pcm(index, _SILENCE)
    assert len(harness.session.snapshot_pcm()) == 1000


@pytest.mark.skipif(not _ONNX.is_file(), reason="silero onnx not downloaded")
async def test_real_silero_tells_speech_from_silence(harness: Harness) -> None:
    with wave.open(str(_SPEECH_WAV), "rb") as wav:
        pcm = resample_mono_pcm16(wav.readframes(wav.getnframes()), wav.getframerate(), 16000)
    pool = VadPool.load(_ONNX, timeout_ms=1000, window_samples=512, sample_rate_hz=16000)

    async def mean_probability(audio: bytes) -> float:
        state = pool.new_state()
        scores: list[float] = []
        for offset in range(0, len(audio) - 1023, 1024):
            result = await pool.infer(audio[offset : offset + 1024], state, 0)
            state = result.state
            scores.append(result.probability)
        return sum(scores) / len(scores)

    speech = await mean_probability(pcm[: 32000 * 5])
    quiet = await mean_probability(b"\x00\x00" * 16000 * 2)
    pool.close()
    assert speech > 0.6
    assert quiet < 0.1


async def test_the_words_that_interrupt_are_kept(harness: Harness) -> None:
    """After a barge-in the caller's turn starts at their first sound, not at the cut."""
    mic = Mic(harness)
    voice = [tone_pcm(index) for index in range(40)]
    for pcm in voice[:25]:
        await mic.feed(pcm)
    saved = harness.session.snapshot_pcm()
    harness.session.barge_in()
    harness.session.restore_pcm(saved)
    mic.seen.clear()
    await mic.feed(voice[25])
    (resumed,) = mic.seen
    assert resumed.payload["speech_start"] == 1
    assert resumed.frame_index is not None
    assert harness.session.get_pcm(resumed.frame_index) == b"".join(voice[:26])
    await mic.feed(voice[26])
    assert mic.seen[-1].payload["speech_start"] == 0
    assert harness.session.utterance_pcm() == b"".join(voice[:27])
