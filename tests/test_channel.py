"""The simulated phone line and room, as sound: length, band, loss, and joints."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from evals.spoken.channel import (
    CHANNELS,
    LINE_RATE,
    MOMENTS,
    PACKET,
    RATE,
    Line,
    channel_named,
    conceal,
    lost_packets,
    mu_law,
    room,
    speech_level,
    to_line,
)


def _pcm(samples: np.ndarray) -> bytes:
    return bytes(np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes())


def _samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64)


def _voice(size: int = RATE, level: float = 3000.0) -> bytes:
    """All frequencies at once, then quiet."""
    voice = np.random.default_rng(7).normal(0.0, level, size)
    voice[size * 3 // 4 :] = 0.0
    return _pcm(voice)


def _tone(hz: float, size: int = RATE, level: float = 8000.0) -> np.ndarray:
    return level * np.sin(2.0 * np.pi * hz * np.arange(size) / RATE)


def _power(pcm: bytes, low: float, high: float) -> float:
    spectrum = np.abs(np.fft.rfft(_samples(pcm))) ** 2
    hz = np.fft.rfftfreq(len(pcm) // 2, 1.0 / RATE)
    return float(np.mean(spectrum[(hz >= low) & (hz < high)]))


@pytest.mark.parametrize("name", CHANNELS)
@pytest.mark.parametrize("size", [1, 319, 5001, RATE])
def test_length_is_kept_and_a_seed_gives_the_same_sound(name: str, size: int) -> None:
    pcm = _voice(size)
    out = CHANNELS[name](pcm, 5)
    assert len(out) == len(pcm)
    assert out == CHANNELS[name](pcm, 5)


def test_the_phone_carries_only_its_band() -> None:
    out = CHANNELS["phone"](_voice(), 0)
    inside = _power(out, 500, 3000)
    assert _power(out, 0, 150) < inside / 300
    assert _power(out, 4300, 8000) < inside / 300


def test_mu_law_error_is_small_next_to_the_sound() -> None:
    for level in (300.0, 3000.0, 30000.0):
        tone = _tone(1000.0, level=level)
        error = mu_law(tone) - tone
        assert 10 * np.log10(np.mean(tone**2) / np.mean(error**2)) > 30.0
    # Known points of G.711: silence, the smallest step, and full scale.
    assert mu_law(np.array([0.0, 8.0, -8.0, 32767.0])).tolist() == [0.0, 8.0, -8.0, 32124.0]


def test_loss_has_the_asked_rate_and_comes_in_runs() -> None:
    lost = lost_packets(200_000, 0.05, seed=3)
    assert lost.mean() == pytest.approx(0.05, abs=0.005)
    starts = np.count_nonzero(lost[1:] & ~lost[:-1])
    assert lost.sum() / starts == pytest.approx(2.0, abs=0.1)
    assert (lost == lost_packets(200_000, 0.05, seed=3)).all()
    assert (lost != lost_packets(200_000, 0.05, seed=4)).any()


def test_a_gap_repeats_the_last_packet_and_fades_out() -> None:
    line = np.full(PACKET * 6, 1000.0)
    out = conceal(line, np.array([False, True, True, True, True, False]))
    assert out[PACKET] == 1000.0
    assert 0.0 < out[PACKET * 2] < 1000.0
    assert not out[PACKET * 4 : PACKET * 5].any()
    assert (out[PACKET * 5 :] == 1000.0).all()


def test_the_room_rings_after_the_voice_and_stays_noisy() -> None:
    click = np.zeros(RATE)
    click[1000:3000] = 8000.0
    out = np.abs(_samples(room(_pcm(click), 0)))
    assert speech_level(_samples(room(_voice(level=8000.0), 0))) < 600.0
    assert out[3000:3400].mean() > 2 * out[-4000:].mean() > 0.0


def test_the_room_uses_recorded_noise_from_a_folder(tmp_path: Path) -> None:
    with wave.open(str(tmp_path / "hum.wav"), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(RATE)
        clip.writeframes(_pcm(_tone(1000.0)))
    out = channel_named("room", tmp_path)(bytes(RATE * 2), 0)
    assert _power(out, 990, 1010) > 1000 * _power(out, 2000, 7000)


def test_a_mouth_too_close_is_cut_off() -> None:
    voice = _samples(_voice(level=3000.0))
    out = np.abs(_samples(CHANNELS["handset_clip"](_pcm(voice), 0)))
    assert np.count_nonzero(out >= 32767) > 100


def test_going_to_the_line_rate_keeps_low_sounds_and_drops_the_rest() -> None:
    kept = _samples(to_line(_pcm(_tone(1000.0))))
    gone = _samples(to_line(_pcm(_tone(6000.0))))
    assert kept.size == LINE_RATE
    assert kept[500:-500].std() == pytest.approx(8000.0 / 2**0.5, rel=0.01)
    assert gone[500:-500].std() < 20.0


@pytest.mark.parametrize("name", [None, *CHANNELS])
@pytest.mark.parametrize("rate", [RATE, LINE_RATE])
def test_a_call_is_whole_frames_with_no_jump_at_the_joints(name: str | None, rate: int) -> None:
    line = Line(CHANNELS[name] if name else None, rate=rate, place=2)
    before = line.silence()
    spoken, tail = line.carry(_pcm(_tone(500.0, size=5000)))
    line.join(spoken, tail, None)
    after = line.silence()
    assert {len(f) for f in [before, *spoken, *tail, after]} == {rate // 50 * 2}
    # The sentence and one frame to fade in. The echo gets its own frames.
    assert (len(spoken), len(tail)) == (17, 30)
    floor = max(np.abs(_samples(line.silence())).max() for _ in range(499))
    for left, right in ((before, spoken[0]), (tail[-1], after)):
        assert abs(_samples(right)[0] - _samples(left)[-1]) <= 2 * floor


def test_a_call_stays_in_one_room() -> None:
    impulse = np.zeros(RATE)
    impulse[0] = 30000.0
    first, second, other = (_samples(room(_pcm(impulse), s))[:2000] for s in (0, 1, MOMENTS))
    assert np.corrcoef(first, second)[0, 1] > 0.9
    assert np.corrcoef(first, other)[0, 1] < 0.9
