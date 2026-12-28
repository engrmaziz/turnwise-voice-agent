"""Agent audio leaves at real-time speed, and a barge-in stops it on both ends."""

import asyncio

from models.tts_cache import TtsCache
from models.tts_pool import TtsPool
from pipeline.event import EventKind, JsonValue
from pipeline.stages.audio_out import AudioOutHandler
from server.playback import PlaybackCursor
from server.transport import CLOSE_INTERNAL, CLOSE_NORMAL, MsgType
from tests.conftest import Harness


class Line:
    """A fake socket and a fake clock. Sleeping is what moves time."""

    def __init__(self, harness: Harness, *, frames: int = 50, pool: TtsPool | None = None) -> None:
        self.now = 100.0
        self.sent: list[tuple[int, int]] = []
        self.hangups: list[int] = []
        self.playback = PlaybackCursor()
        self.acks = True
        size = harness.settings.tts_pcm_bytes
        self.pool = pool or TtsPool.stub(
            timeout_ms=800, frame_bytes=size, pcm=b"\x01\x00" * (size // 2 * frames)
        )
        self.handler = AudioOutHandler(
            session=harness.session,
            settings=harness.settings,
            metrics=harness.metrics,
            pool=self.pool,
            cache=TtsCache(warmup_ids=frozenset()),
            playback=self.playback,
            send=self.send,
            hangup=self.hangup,
            clock=lambda: self.now,
            sleep=self.sleep,
        )
        self._harness = harness

    async def send(self, data: bytes) -> None:
        kind, index = data[0], int.from_bytes(data[1:5], "little")
        self.sent.append((kind, index))
        if self.acks and kind == MsgType.PCM:
            self.playback.ack(index)

    async def hangup(self, code: int) -> None:
        self.hangups.append(code)

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)

    async def say(self, text: str = "hello there", **payload: int) -> None:
        body: dict[str, JsonValue] = {
            "text": text,
            "voice": "default",
            "speed": 1.0,
            "first_chunk": 1,
            **payload,
        }
        await self.handler(self._harness.session.create_event(EventKind.TTS_CHUNK, body))

    def frames(self) -> list[int]:
        return [index for kind, index in self.sent if kind == MsgType.PCM]


async def _settle(harness: Harness) -> None:
    for _ in range(500):
        if harness.session.speaking_task_count == 0:
            return
        await asyncio.sleep(0)
    raise AssertionError("agent never stopped speaking")


async def test_only_the_lead_is_sent_at_once(harness: Harness) -> None:
    line = Line(harness)
    await line.say()
    lead = harness.settings.tts_lead_ms // harness.settings.tts_frame_ms
    assert lead <= len(line.frames()) <= lead + 1
    assert harness.session.speaking_task_count == 1
    await _settle(harness)
    assert line.frames() == list(range(50))
    # 50 frames of 20 ms take a second to play, less rounding on the last sleep.
    assert 0.98 <= line.now - 100.0 <= 1.04
    line.pool.close()


async def test_barge_in_drops_the_rest_and_flushes_the_client(harness: Harness) -> None:
    line = Line(harness)
    await line.say()
    for _ in range(5):
        await asyncio.sleep(0)
    sent_before = len(line.frames())
    assert sent_before < 50
    harness.session.barge_in()
    await line.handler(harness.session.create_event(EventKind.BARGE_IN, {"played_text": ""}))
    for _ in range(20):
        await asyncio.sleep(0)
    assert len(line.frames()) == sent_before
    assert line.sent[-1] == (MsgType.FLUSH, 50)
    assert harness.session.speaking_task_count == 0
    line.pool.close()


async def test_a_late_ack_for_discarded_audio_is_ignored(harness: Harness) -> None:
    line = Line(harness)
    line.acks = False
    await line.say()
    harness.session.barge_in()
    await line.handler(harness.session.create_event(EventKind.BARGE_IN, {"played_text": ""}))
    await line.say("new reply")
    assert line.playback.ack(3) is False
    assert line.playback.acked_frame == -1
    assert line.frames()[-1] >= 50
    assert line.playback.ack(line.frames()[-1]) is True
    await line.handler.aclose()
    line.pool.close()


async def test_goodbye_plays_out_before_the_call_ends(harness: Harness) -> None:
    line = Line(harness, frames=20)
    await line.say("Goodbye.", end_call=1)
    assert line.hangups == []
    await _settle(harness)
    assert line.frames() == list(range(20))
    assert line.hangups == [CLOSE_NORMAL]
    line.pool.close()


async def test_a_client_that_never_acks_does_not_hold_the_floor(harness: Harness) -> None:
    line = Line(harness, frames=5)
    line.acks = False
    await line.say()
    await _settle(harness)
    assert line.now - 100.0 <= 0.7
    line.pool.close()


async def test_no_voice_at_all_hangs_up(harness: Harness) -> None:
    line = Line(harness, pool=TtsPool.unavailable(timeout_ms=50))
    await line.say()
    assert line.hangups == [CLOSE_INTERNAL]
    assert line.handler.closed is True
