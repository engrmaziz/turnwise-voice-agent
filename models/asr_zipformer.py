"""CPU Zipformer via sherpa-onnx. Import happens at load, not at module import."""

from __future__ import annotations

import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import structlog
from numpy.typing import NDArray

from models.asr_types import AsrHypothesis, WordConf

_LOG = structlog.get_logger("models.asr_zipformer")
# The encoder works in 320 ms chunks plus right context. A shorter tail leaves the
# last word in the buffer: "two thirty" came back as "TWO THIR" with 0.5 s.
_TAIL_PAD_S = 0.8
# The model does not level its input. A quiet voice with line hiss came back empty, and
# the same sound made louder came back right. Loudness is the root mean square of full
# scale. A voice below the first number is brought up to the second, by 24 dB at most.
_QUIET = 0.05
_USUAL = 0.12
_MAX_GAIN = 16.0
_LEVEL_FRAME_S = 0.02


class _SherpaStream(Protocol):
    def accept_waveform(self, sample_rate: int, samples: NDArray[np.float32]) -> None: ...

    def input_finished(self) -> None: ...


class ZipformerRecognizer(Protocol):
    def create_stream(self, hotwords: str | None = None) -> _SherpaStream: ...

    def is_ready(self, stream: _SherpaStream) -> bool: ...

    def decode_stream(self, stream: _SherpaStream) -> None: ...

    def get_result(self, stream: _SherpaStream) -> object: ...

    def tokens(self, stream: _SherpaStream) -> list[str]: ...

    def ys_probs(self, stream: _SherpaStream) -> list[float]: ...


def pcm16_to_float32(pcm: bytes) -> NDArray[np.float32]:
    if len(pcm) % 2 != 0:
        raise ValueError("asr pcm length must be even")
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def quiet_gain(samples: NDArray[np.float32], sample_rate: int) -> float:
    """How much louder to play an utterance, from the sound around its start.

    One gain for the whole utterance, so the pauses inside it do not swell. A voice of
    ordinary loudness is left as it is.
    """
    size = int(sample_rate * _LEVEL_FRAME_S)
    frames = samples[: samples.size // size * size].reshape(-1, size)
    # Loudest 100 ms. One frame alone may be a click.
    if len(frames) < 5:
        return 1.0
    loud = float(np.mean(np.sort(np.sqrt(np.mean(frames**2, axis=1)))[-5:]))
    return min(_MAX_GAIN, _USUAL / loud) if 0.0 < loud < _QUIET else 1.0


def write_bpe_vocab(model: Path, dest: Path) -> None:
    """Sherpa wants the word pieces as text. The locked model has them in binary."""
    import sentencepiece as spm

    processor = spm.SentencePieceProcessor()
    processor.Load(str(model))
    rows = [
        f"{processor.id_to_piece(index)}\t{processor.get_score(index)}"
        for index in range(processor.get_piece_size())
    ]
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")


def join_hotword_phrases(words: tuple[str, ...]) -> str:
    """Sherpa ``create_stream`` separates phrases with ``/``; this model is uppercase BPE."""
    phrases = [phrase for word in words if (phrase := _hotword_phrase(word))]
    return "/".join(phrases)


def _hotword_phrase(word: str) -> str:
    cleaned = word.replace("Dr.", " ").replace(".", " ")
    return " ".join(cleaned.upper().split())


def load_zipformer_recognizer(
    *,
    encoder: Path,
    decoder: Path,
    joiner: Path,
    tokens: Path,
    sample_rate: int,
    hotword_score: float,
    bpe_model: Path | None = None,
) -> ZipformerRecognizer:
    import sherpa_onnx

    model = bpe_model if bpe_model is not None else tokens.with_name("bpe.model")
    # Read once while loading. The weights folder is read-only in the container.
    with tempfile.TemporaryDirectory(prefix="turnwise-") as scratch:
        vocab = Path(scratch) / "bpe.vocab"
        write_bpe_vocab(model, vocab)
        loaded = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=1,
            sample_rate=int(sample_rate),
            feature_dim=80,
            decoding_method="modified_beam_search",
            max_active_paths=4,
            enable_endpoint_detection=False,
            hotwords_score=hotword_score,
            modeling_unit="bpe",
            bpe_vocab=str(vocab),
            model_type="zipformer2",
            provider="cpu",
        )
    return cast(ZipformerRecognizer, loaded)


def warmup_recognizer(recognizer: ZipformerRecognizer, sample_rate: int) -> None:
    """ORT init belongs on load, not on the first caller frame."""
    stream = recognizer.create_stream()
    silence = np.zeros(sample_rate, dtype=np.float32)
    stream.accept_waveform(sample_rate, silence)
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)
    recognizer.get_result(stream)


def decode_utterance(
    recognizer: ZipformerRecognizer,
    pcm: bytes,
    sample_rate: int,
    *,
    generation: int = 0,
    hotwords: tuple[str, ...] = (),
) -> tuple[AsrHypothesis, float]:
    """Stream pcm, then time the post-audio drain. Drain is finalize, not RTF."""
    utterance = ZipformerUtterance(
        recognizer=recognizer,
        generation=generation,
        sample_rate=sample_rate,
        hotwords=hotwords,
    )
    frame = sample_rate * 2 // 50
    for offset in range(0, len(pcm), frame):
        utterance.push(pcm[offset : offset + frame])
    started = time.perf_counter()
    final = utterance.finish()
    drain_ms = (time.perf_counter() - started) * 1000.0
    return final, drain_ms


@dataclass(slots=True)
class ZipformerUtterance:
    recognizer: ZipformerRecognizer
    generation: int
    sample_rate: int
    hotwords: tuple[str, ...] = ()
    _stream: _SherpaStream | None = field(default=None, repr=False)
    # Set by the first sound pushed: the pre-roll and the start of the voice.
    _gain: float = field(default=0.0, repr=False)

    def set_hotwords(self, words: tuple[str, ...]) -> None:
        self.hotwords = words
        self._stream = None

    def push(self, pcm: bytes) -> AsrHypothesis:
        stream = self._ensure_stream()
        samples = pcm16_to_float32(pcm)
        if not self._gain:
            self._gain = quiet_gain(samples, self.sample_rate)
        if self._gain > 1.0:
            # A soft start and a loud middle: turn down rather than clip.
            peak = float(np.max(np.abs(samples), initial=0.0))
            self._gain = max(1.0, min(self._gain, 1.0 / max(peak, 1e-6)))
            samples = samples * np.float32(self._gain)
        stream.accept_waveform(self.sample_rate, samples)
        self._decode(stream)
        text = str(self.recognizer.get_result(stream))
        return _hypothesis(text, self.generation, is_final=False)

    def settle(self, silent_s: float) -> AsrHypothesis:
        """The words so far, the last one included.

        ``silent_s`` is the silence already heard. The rest of the pad is added at
        once instead of waiting for it.
        """
        stream = self._ensure_stream()
        pad_s = max(0.0, _TAIL_PAD_S - silent_s)
        stream.accept_waveform(
            self.sample_rate, np.zeros(int(pad_s * self.sample_rate), dtype=np.float32)
        )
        self._decode(stream)
        return self._final(stream)

    def finish(self) -> AsrHypothesis:
        stream = self._ensure_stream()
        tail = np.zeros(int(_TAIL_PAD_S * self.sample_rate), dtype=np.float32)
        stream.accept_waveform(self.sample_rate, tail)
        stream.input_finished()
        self._decode(stream)
        return self._final(stream)

    def _final(self, stream: _SherpaStream) -> AsrHypothesis:
        text = str(self.recognizer.get_result(stream))
        scores = word_confidences(self.recognizer.tokens(stream), self.recognizer.ys_probs(stream))
        return _hypothesis(text, self.generation, is_final=True, scores=scores)

    def _ensure_stream(self) -> _SherpaStream:
        if self._stream is None:
            if self.hotwords:
                joined = join_hotword_phrases(self.hotwords)
                self._stream = self.recognizer.create_stream(joined)
                _LOG.debug(
                    "zipformer_hotword_stream",
                    phrases=len(self.hotwords),
                    joined_chars=len(joined),
                )
            else:
                self._stream = self.recognizer.create_stream()
        return self._stream

    def _decode(self, stream: _SherpaStream) -> None:
        while self.recognizer.is_ready(stream):
            self.recognizer.decode_stream(stream)


def word_confidences(tokens: list[str], log_probs: list[float]) -> tuple[float, ...]:
    """Geometric mean of the BPE token probabilities in each word."""
    if len(tokens) != len(log_probs):
        return ()
    words: list[list[float]] = []
    for token, log_prob in zip(tokens, log_probs, strict=True):
        if token.startswith((" ", "\u2581")) or not words:
            words.append([])
        words[-1].append(log_prob)
    return tuple(math.exp(min(0.0, sum(word) / len(word))) for word in words)


def _hypothesis(
    text: str, generation: int, *, is_final: bool, scores: tuple[float, ...] = ()
) -> AsrHypothesis:
    stripped = text.strip()
    parts = stripped.split()
    aligned: tuple[float | None, ...] = (
        scores if len(scores) == len(parts) else (None,) * len(parts)
    )
    words = tuple(
        WordConf(text=token, start_ms=0, end_ms=0, confidence=score)
        for token, score in zip(parts, aligned, strict=True)
    )
    return AsrHypothesis(
        text=stripped,
        words=words,
        stable_prefix=stripped,
        generation=generation,
        is_final=is_final,
    )
