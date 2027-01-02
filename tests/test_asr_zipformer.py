"""Zipformer pool: missing weights raise; real decode is skipped in CI."""

import importlib.util
import wave
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from models.asr_pool import AsrPool
from models.asr_zipformer import (
    ZipformerRecognizer,
    ZipformerUtterance,
    join_hotword_phrases,
    quiet_gain,
)
from pipeline.audio.format import resample_mono_pcm16
from tests.conftest import Harness

_ENCODER = Path("models/weights/zipformer/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx")
_WAV = Path("docs/results/bench/fixtures/north_wind.wav")


def _zipformer_ready() -> bool:
    return importlib.util.find_spec("sherpa_onnx") is not None and _ENCODER.is_file()


def test_join_hotword_phrases_uppercases_roster() -> None:
    assert join_hotword_phrases(("Dr. Khan", "Dr. Avery Lang")) == "KHAN/AVERY LANG"


def _hum(level: float, seconds: float = 0.5) -> np.ndarray:
    at = np.arange(int(16000 * seconds)) / 16000
    hum = level * np.sqrt(2.0) * np.sin(2 * np.pi * 400 * at)
    return np.asarray(hum, dtype=np.float32)


def test_only_a_quiet_voice_is_made_louder() -> None:
    assert quiet_gain(_hum(0.15), 16000) == 1.0
    assert quiet_gain(_hum(0.06), 16000) == 1.0
    assert quiet_gain(_hum(0.02), 16000) == pytest.approx(6.0, rel=0.02)
    # A floor with no voice in it, silence, and too little sound to judge.
    assert quiet_gain(_hum(0.0001), 16000) == 16.0
    assert quiet_gain(np.zeros(8000, dtype=np.float32), 16000) == 1.0
    assert quiet_gain(_hum(0.02, seconds=0.02), 16000) == 1.0


class _Ear:
    """A recognizer that only keeps what it is given."""

    def __init__(self) -> None:
        self.heard: list[np.ndarray] = []

    def create_stream(self, hotwords: str | None = None) -> "_Ear":
        return self

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        self.heard.append(samples)

    def input_finished(self) -> None:
        return None

    def is_ready(self, stream: "_Ear") -> bool:
        return False

    def decode_stream(self, stream: "_Ear") -> None:
        return None

    def get_result(self, stream: "_Ear") -> str:
        return ""

    def tokens(self, stream: "_Ear") -> list[str]:
        return []

    def ys_probs(self, stream: "_Ear") -> list[float]:
        return []


def test_one_gain_for_the_whole_utterance_and_no_clipping() -> None:
    ear = _Ear()
    utterance = ZipformerUtterance(
        recognizer=cast(ZipformerRecognizer, ear), generation=0, sample_rate=16000
    )
    parts = [_hum(0.02), _hum(0.001, 0.02), _hum(0.5, 0.02), _hum(0.02, 0.02)]
    for part in parts:
        utterance.push((part * 32767).astype("<i2").tobytes())
    start, pause, shout, after = (float(np.max(np.abs(item))) for item in ear.heard)
    assert start == pytest.approx(0.12 * 2**0.5, rel=0.02)
    # The pause is raised by the same six, not up to the level of a voice.
    assert pause == pytest.approx(0.006 * 2**0.5, rel=0.05)
    assert shout == pytest.approx(1.0, rel=0.01)
    assert after < start


def test_zipformer_missing_encoder_raises(tmp_path: Path, harness: Harness) -> None:
    configured = harness.settings.model_copy(
        update={
            "asr_backend": "zipformer",
            "asr_zipformer_encoder_path": str(tmp_path / "missing.onnx"),
        }
    )
    with pytest.raises(FileNotFoundError, match="zipformer weight missing"):
        AsrPool.zipformer(configured, harness.metrics)


@pytest.mark.skipif(
    not _zipformer_ready() or not _WAV.is_file(),
    reason="zipformer extra or wav missing",
)
def test_loading_leaves_the_weights_folder_alone(harness: Harness) -> None:
    before = {path: path.stat().st_mtime_ns for path in _ENCODER.parent.iterdir()}
    AsrPool.zipformer(harness.settings, harness.metrics).close()
    assert {path: path.stat().st_mtime_ns for path in _ENCODER.parent.iterdir()} == before


@pytest.mark.skipif(
    not _zipformer_ready() or not _WAV.is_file(),
    reason="zipformer extra or wav missing",
)
async def test_zipformer_decodes_north_wind(harness: Harness) -> None:
    configured = harness.settings.model_copy(update={"asr_finish_timeout_ms": 5000})
    pool = AsrPool.zipformer(configured, harness.metrics)
    stream = pool.start_stream(
        harness.session.session_id,
        harness.session.generation,
        live=lambda: harness.session.generation,
        speaking=lambda: True,
    )
    with wave.open(str(_WAV), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
        src_hz = wav.getframerate()
    pcm = resample_mono_pcm16(raw, src_hz, harness.settings.ws_sample_rate_hz)
    frame = harness.settings.ws_sample_rate_hz * 2 // 50
    for offset in range(0, len(pcm), frame):
        await stream.push(pcm[offset : offset + frame])
    result = await stream.finish()
    pool.close()
    assert result is not None
    assert result.is_final
    spoken = result.text.upper()
    assert "NORTH" in spoken
    assert "WIND" in spoken


def test_word_confidence_groups_tokens_by_word() -> None:
    from models.asr_zipformer import word_confidences

    scores = word_confidences([" DO", "C", "TOR", " KHAN"], [0.0, 0.0, 0.0, -0.6931472])
    assert scores == pytest.approx((1.0, 0.5))
    assert word_confidences([" A"], []) == ()
