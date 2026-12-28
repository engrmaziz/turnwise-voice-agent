"""In-memory phrase cache. Warmup runs at process start, not per call."""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from dialogue.templates import TemplateCatalog, load_templates
from models.tts_pool import TtsError, TtsJob, TtsPool, TtsResult
from nlp.chunker import chunk_stream
from nlp.tn import TnContext, normalize_for_tts
from pipeline.metrics import StageMetrics
from server.config import Settings

Synth = Callable[[TtsJob], bytes]


def cache_key(text: str, voice: str, speed: float) -> str:
    blob = f"{text}|{voice}|{speed:.2f}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class TtsCache:
    """Process-local PCM keyed by sha256(text|voice|speed).

    Warm phrases stay for the life of the process. Everything else is kept most
    recently used first, up to ``max_entries``, so memory stays flat however
    many callers say their names.
    """

    def __init__(
        self, *, warmup_texts: frozenset[str] = frozenset(), max_entries: int = 256
    ) -> None:
        self._warm: dict[str, bytes] = {}
        self._recent: OrderedDict[str, bytes] = OrderedDict()
        self._warmup_texts = warmup_texts
        self._max_entries = max(1, max_entries)

    def __len__(self) -> int:
        return len(self._warm) + len(self._recent)

    def lookup(self, text: str, voice: str, speed: float) -> bytes | None:
        key = cache_key(text, voice, speed)
        if key in self._recent:
            self._recent.move_to_end(key)
            return self._recent[key]
        return self._warm.get(key)

    def store(
        self, text: str, voice: str, speed: float, pcm: bytes, *, warmup: bool = False
    ) -> str:
        key = cache_key(text, voice, speed)
        if warmup:
            self._warm[key] = pcm
            return key
        self._recent[key] = pcm
        self._recent.move_to_end(key)
        while len(self._recent) > self._max_entries:
            self._recent.popitem(last=False)
        return key

    def is_warmup(self, text: str) -> bool:
        return text in self._warmup_texts


def warmup_texts(settings: Settings) -> tuple[str, ...]:
    """Every fixed sentence, cut and normalized exactly as a live call would.

    The cache is keyed by the text the voice receives. Warming the raw template
    would fill it with phrases no call ever looks up.
    """
    known = {
        "clinic": settings.clinic_name,
        "emergency_number": settings.emergency_number,
        "crisis_number": settings.crisis_number,
    }
    out: dict[str, None] = {}
    for line in _fixed_lines(load_templates()):
        for name, value in known.items():
            line = line.replace("{" + name + "}", value)
        for sentence in re.split(r"(?<=[.?!])\s+(?=[A-Z{])", line):
            if "{" not in sentence:
                for first in (True, False):
                    out.update(dict.fromkeys(_spoken_pieces(sentence, first, settings)))
    return tuple(out)


def _fixed_lines(catalog: TemplateCatalog) -> list[str]:
    lines = [*catalog.warmup.values(), *(item.text for item in catalog.by_action.values())]
    for ask in catalog.ask.values():
        lines += [ask.first, ask.again, ask.short]
    return [*lines, *catalog.phrase.values()]


def _spoken_pieces(sentence: str, first: bool, settings: Settings) -> list[str]:
    pieces: list[str] = []
    rest = sentence
    while rest.strip():
        flushed, remainder = chunk_stream(rest, first, settings)
        if not flushed:
            flushed, remainder = [rest.strip()], ""
        pieces += [normalize_for_tts(piece, TnContext()) for piece in flushed]
        rest, first = remainder, False
    return pieces


def warmup_cache(
    cache: TtsCache,
    pool: TtsPool,
    settings: Settings,
    *,
    stop: threading.Event | None = None,
) -> None:
    """Fill the fixed phrases. Failures leave a hole counted at runtime.

    Error phrases come first: they are needed exactly when synthesis fails.
    """
    if not pool.available or pool.synth_sync is None:
        return
    voice = settings.tts_voice
    speed = settings.tts_speed
    for text in warmup_texts(settings):
        if stop is not None and stop.is_set():
            return
        try:
            pcm = pool.synth_sync(text, voice, speed)
        except TtsError:
            continue
        if not pcm:
            continue
        cache.store(text, voice, speed, pcm, warmup=True)


async def cached_synthesize(
    cache: TtsCache,
    pool: TtsPool,
    job: TtsJob,
    *,
    live: Callable[[], int],
    metrics: StageMetrics,
) -> TtsResult | None:
    started = time.perf_counter()
    hit = cache.lookup(job.text, job.voice, job.speed)
    if hit is not None:
        if live() != job.generation:
            return None
        metrics.tts_cache_hits.inc()
        latency_ms = (time.perf_counter() - started) * 1000.0
        if job.first_chunk:
            metrics.tts_first_chunk.observe(latency_ms / 1000.0)
        return TtsResult(pcm=hit, generation=job.generation, cache_hit=True, latency_ms=latency_ms)
    metrics.tts_cache_misses.inc()
    if cache.is_warmup(job.text):
        metrics.tts_cache_miss_warmup.inc()
    result = await pool.synthesize(job, live=live)
    if result is None:
        return None
    cache.store(job.text, job.voice, job.speed, result.pcm)
    latency_ms = (time.perf_counter() - started) * 1000.0
    if job.first_chunk:
        metrics.tts_first_chunk.observe(latency_ms / 1000.0)
    return TtsResult(
        pcm=result.pcm,
        generation=result.generation,
        cache_hit=False,
        latency_ms=latency_ms,
    )
