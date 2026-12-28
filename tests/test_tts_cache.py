"""Phrase cache: a second lookup skips the pool. Warmup misses are counted."""

import pytest

from dialogue.planner import compose
from dialogue.slots import DialogueState
from models.tts_cache import TtsCache, cached_synthesize, warmup_texts
from models.tts_pool import TtsJob, TtsPool
from pipeline.event import Event, EventKind
from pipeline.stages.chunker import ChunkerHandler
from pipeline.stages.tts_norm import TtsNormHandler
from tests.conftest import Harness
from tests.support import counter_value


def _job(text: str, *, first_chunk: bool = True) -> TtsJob:
    return TtsJob(
        session_id="s",
        generation=0,
        text=text,
        voice="default",
        speed=1.0,
        first_chunk=first_chunk,
    )


def _counted_stub(*, frame_bytes: int) -> tuple[TtsPool, list[int]]:
    inner = TtsPool.stub(timeout_ms=800, frame_bytes=frame_bytes)
    calls = [0]
    original = inner.synth_sync

    def counted(text: str, voice: str, speed: float) -> bytes:
        calls[0] += 1
        assert original is not None
        return original(text, voice, speed)

    inner.synth_sync = counted
    return inner, calls


async def test_second_lookup_skips_the_pool(harness: Harness) -> None:
    pool, calls = _counted_stub(frame_bytes=harness.settings.tts_pcm_bytes)
    cache = TtsCache()
    job = _job("hello there")
    first = await cached_synthesize(cache, pool, job, live=lambda: 0, metrics=harness.metrics)
    second = await cached_synthesize(cache, pool, job, live=lambda: 0, metrics=harness.metrics)
    pool.close()
    assert first is not None and second is not None
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert calls[0] == 1
    assert counter_value(harness.metrics.tts_cache_hits) == 1.0
    assert counter_value(harness.metrics.tts_cache_misses) == 1.0


async def test_warmup_miss_increments_counter(harness: Harness) -> None:
    phrases = warmup_texts(harness.settings)
    pool, _calls = _counted_stub(frame_bytes=harness.settings.tts_pcm_bytes)
    cache = TtsCache(warmup_texts=frozenset(phrases))
    result = await cached_synthesize(
        cache, pool, _job(phrases[0]), live=lambda: 0, metrics=harness.metrics
    )
    pool.close()
    assert result is not None
    assert result.cache_hit is False
    assert counter_value(harness.metrics.tts_cache_miss_warmup) == 1.0


def test_memory_is_bounded_and_warm_phrases_stay() -> None:
    cache = TtsCache(max_entries=2)
    cache.store("Goodbye.", "v", 1.0, b"w", warmup=True)
    for name in ("one", "two", "three"):
        cache.store(name, "v", 1.0, name.encode())
    assert len(cache) == 3
    assert cache.lookup("one", "v", 1.0) is None
    assert cache.lookup("three", "v", 1.0) == b"three"
    assert cache.lookup("Goodbye.", "v", 1.0) == b"w"


@pytest.mark.parametrize("action", ["say_greeting", "ask_intent", "urgent_message", "ask_more"])
async def test_a_live_call_finds_the_warm_phrases(harness: Harness, action: str) -> None:
    """The warm text must match what the chunker and the normalizer make of a real SAY."""
    warm = set(warmup_texts(harness.settings))
    heard: list[str] = []

    async def collect(event: Event) -> None:
        heard.append(str(event.payload["text"]))

    norm = TtsNormHandler(
        session=harness.session, settings=harness.settings, metrics=harness.metrics, forward=collect
    )
    chunker = ChunkerHandler(
        session=harness.session, settings=harness.settings, metrics=harness.metrics, forward=norm
    )
    state = DialogueState(last_action=action, last_guard="kw")
    _, text = compose(state, harness.settings, harness.session.now)
    await chunker(harness.session.create_event(EventKind.SAY, {"text": text}))
    assert heard
    assert set(heard) <= warm
