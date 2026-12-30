"""What a phone line or a far microphone does to a voice, in simulation.

    uv run python -m evals.spoken.run --channel phone --rate 8000

Each channel takes 16 kHz mono PCM16 and a seed, and returns the same number of samples.
``seed // MOMENTS`` picks the place (the room and its noise) and the whole seed picks the
moment (which packets are lost), so one call stays in one room.

Simplified: a real phone smooths the joints of a repeated packet, and this one does not.
There is no jitter, no line echo, no mobile codec, and no echo of the agent's own voice.
The room is a formula, not a recording. It has one still talker and no noise reduction.
"""

from __future__ import annotations

import math
import wave
from collections.abc import Callable
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Samples = NDArray[np.float64]
Channel = Callable[[bytes, int], bytes]

RATE = 16000
LINE_RATE = 8000
PACKET = LINE_RATE // 50
MOMENTS = 1000
# Loudness as the root mean square of PCM16 while someone speaks.
WEAK_LINE_LEVEL = 700.0
HISS_LEVEL = 40.0
FAR_LEVEL = 500.0
ROOM_SNR_DB = 15.0
CLIPPED_LEVEL = 14000.0
# Below this nobody is speaking, so the level is left alone.
SILENCE_LEVEL = 60.0


def _read(pcm: bytes) -> Samples:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float64)


def _write(samples: Samples) -> bytes:
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


def _convolve(samples: Samples, kernel: Samples) -> Samples:
    size = samples.size + kernel.size - 1
    fft = 1 << max(1, size - 1).bit_length()
    product = np.fft.rfft(samples, fft) * np.fft.rfft(kernel, fft)
    return np.asarray(np.fft.irfft(product, fft)[:size], dtype=np.float64)


def _filter(samples: Samples, kernel: Samples) -> Samples:
    """Convolution with an odd, symmetric kernel, without its delay."""
    half = kernel.size // 2
    return _convolve(samples, kernel)[half : half + samples.size]


def _low_pass(hz: float, taps: int = 255) -> Samples:
    at = np.arange(taps) - taps // 2
    cut = 2.0 * hz / RATE
    return np.asarray(cut * np.sinc(cut * at) * np.hamming(taps), dtype=np.float64)


PHONE_BAND = _low_pass(3400.0) - _low_pass(300.0)
# Every second tap but the middle is zero, so going up to 16 kHz keeps the 8 kHz samples.
HALF_BAND = _low_pass(LINE_RATE / 2)


def to_line(pcm: bytes) -> bytes:
    """16 kHz down to the 8 kHz that a phone bridge sends."""
    return _write(_filter(_read(pcm), HALF_BAND)[::2])


def _from_line_rate(samples: Samples, size: int) -> Samples:
    spread = np.zeros(size)
    spread[::2] = samples
    return _filter(spread, HALF_BAND) * 2.0


def mu_law(samples: Samples) -> Samples:
    """One G.711 mu-law encode and decode: 8 bits a sample, finer near zero."""
    size = np.minimum(np.abs(np.rint(samples)), 32635).astype(np.int64) + 132
    segment = np.floor(np.log2(size)).astype(np.int64) - 7
    step = (size >> (segment + 3)) & 0x0F
    decoded = (((step << 3) + 132) << segment) - 132
    return np.where(samples < 0, -decoded, decoded).astype(np.float64)


def lost_packets(count: int, loss: float, seed: int, burst: float = 2.0) -> NDArray[np.bool_]:
    """Which packets never arrive. Losses come in runs of ``burst`` on average."""
    draws = np.random.default_rng(seed).random(count)
    starts = loss / (1.0 - loss) / burst
    lost = np.zeros(count, dtype=np.bool_)
    down = False
    for index, draw in enumerate(draws):
        down = bool(draw >= 1.0 / burst) if down else bool(draw < starts)
        lost[index] = down
    return lost


def conceal(samples: Samples, lost: NDArray[np.bool_]) -> Samples:
    """Repeat the last good packet over a gap. Full for 10 ms, then silent by 60 ms."""
    out = samples.copy()
    last = np.zeros(PACKET)
    gap = 0
    for index, missing in enumerate(lost):
        here = slice(index * PACKET, min((index + 1) * PACKET, out.size))
        if not missing:
            last, gap = out[here], 0
            continue
        ms = (gap * PACKET + np.arange(PACKET)) * 1000.0 / LINE_RATE
        faded = last * np.clip((60.0 - ms) / 50.0, 0.0, 1.0)
        out[here] = faded[: here.stop - here.start]
        gap += 1
    return out


def speech_level(samples: Samples) -> float:
    """Loudness of the parts with a voice in them, so pauses do not count."""
    frames = samples[: samples.size // 320 * 320].reshape(-1, 320)
    if not frames.size:
        return 0.0
    power = np.mean(frames**2, axis=1)
    return math.sqrt(float(np.mean(power[power >= 0.01 * power.max()])))


def _at_level(samples: Samples, level: float) -> Samples:
    now = speech_level(samples)
    return samples if now < SILENCE_LEVEL else samples * (level / now)


def _phone(pcm: bytes, seed: int, *, loss: float, level: float | None, hiss: float) -> bytes:
    voice = _read(pcm)
    if level is not None:
        voice = _at_level(voice, level)
    line = _filter(voice, PHONE_BAND)[::2]
    rng = np.random.default_rng((seed, 1))
    line = mu_law(line + rng.normal(0.0, hiss, line.size))
    line = conceal(line, lost_packets(math.ceil(line.size / PACKET), loss, seed))
    return _write(_from_line_rate(line, voice.size))


def room_echo(rng: np.random.Generator) -> Samples:
    """Impulse response 1.5 to 3 m from a talker: direct sound, reflections, and decay."""
    rt60 = rng.uniform(0.3, 0.6)
    distance = rng.uniform(1.5, 3.0)
    volume = rng.uniform(35.0, 70.0)
    # Direct against reverberant sound, from Sabine. A mouth facing you adds 3 dB.
    reach = 0.057 * math.sqrt(volume / rt60)
    direct_to_echo = 2.0 * (reach / distance) ** 2
    at = np.arange(int(rt60 * RATE)) / RATE
    tail = rng.normal(0.0, 1.0, at.size) * 10.0 ** (-3.0 * at / rt60)
    # The first reflections are single arrivals, not yet a dense tail. Same energy.
    early = int(0.02 * RATE)
    tail[:early] *= (rng.random(early) < 0.03) / math.sqrt(0.03)
    tail[0] = 0.0
    tail *= math.sqrt(1.0 / (direct_to_echo * float(np.sum(tail**2))))
    tail[0] = 1.0
    return np.asarray(tail, dtype=np.float64)


@lru_cache(maxsize=8)
def _clip(path: Path) -> Samples:
    with wave.open(str(path), "rb") as clip:
        shape = (clip.getframerate(), clip.getnchannels(), clip.getsampwidth())
        if shape != (RATE, 1, 2):
            raise ValueError(f"{path} must be 16 kHz mono PCM16")
        return _read(clip.readframes(clip.getnframes()))


def _pink(size: int, rng: np.random.Generator) -> Samples:
    spectrum = np.fft.rfft(rng.normal(0.0, 1.0, size))
    spectrum /= np.sqrt(np.maximum(np.arange(spectrum.size), 1.0))
    return np.asarray(np.fft.irfft(spectrum, size), dtype=np.float64)


def background(size: int, seed: int, folder: Path | None) -> Samples:
    """Noise of loudness 1: a stretch of one recording, or pink noise with no folder."""
    place = np.random.default_rng(seed // MOMENTS)
    moment = np.random.default_rng((seed, 2))
    # A white or pink noise file is not a place.
    clips = sorted(p for p in folder.glob("*.wav") if "_noise" not in p.name) if folder else []
    if clips:
        whole = _clip(clips[int(place.integers(len(clips)))])
        start = int(moment.integers(whole.size))
        noise = np.take(whole, np.arange(start, start + size), mode="wrap")
    else:
        noise = whole = _pink(max(size, RATE), moment)
    return noise[:size] / math.sqrt(float(np.mean(whole**2)))


def room(pcm: bytes, seed: int, *, noise_dir: Path | None = None) -> bytes:
    """A laptop across the room: echo, a low level, and whatever else is going on there."""
    voice = _read(pcm)
    echo = room_echo(np.random.default_rng((seed // MOMENTS, 3)))
    far = _at_level(_convolve(voice, echo)[: voice.size], FAR_LEVEL)
    level = FAR_LEVEL / 10.0 ** (ROOM_SNR_DB / 20.0)
    return _write(far + level * background(voice.size, seed, noise_dir))


def handset_clip(pcm: bytes, seed: int) -> bytes:
    """A mouth too close to the microphone: the tops of the wave are cut off."""
    voice = _read(pcm)
    hum = np.random.default_rng(seed).normal(0.0, HISS_LEVEL, voice.size)
    return _write(_at_level(voice, CLIPPED_LEVEL) + hum)


CHANNELS: dict[str, Channel] = {
    "phone": partial(_phone, loss=0.01, level=None, hiss=0.0),
    "phone_bad": partial(_phone, loss=0.05, level=WEAK_LINE_LEVEL, hiss=HISS_LEVEL),
    "room": room,
    "handset_clip": handset_clip,
}


def channel_named(name: str, noise_dir: Path | None = None) -> Channel:
    return partial(room, noise_dir=noise_dir) if name == "room" else CHANNELS[name]


class Line:
    """One call's channel, cut into 20 ms frames at the rate the caller connects with.

    A sentence goes through whole, with quiet after it for the echo to die in. Between
    sentences the channel's own floor plays. The two are faded into each other over one
    frame, so the noise has no gaps or clicks. Packets are lost afresh in each sentence.
    """

    TAIL_S = 0.6
    FLOOR_S = 10

    def __init__(self, channel: Channel | None, *, rate: int = RATE, place: int = 0) -> None:
        if rate not in {RATE, LINE_RATE}:
            raise ValueError(f"rate must be {RATE} or {LINE_RATE}")
        self.rate = rate
        self.frame = rate // 50
        self._channel = channel
        self._seed = place * MOMENTS
        self._sentence = 0
        self._next = 0
        floor = self._frames(np.zeros(self.FLOOR_S * RATE + 320))
        # The end runs into the start, so the floor can go round.
        self._floor = [self._fade(floor[-1], floor[0]), *floor[1:-1]]

    def _frames(self, voice: Samples) -> list[bytes]:
        """Through the channel. A microphone is never silent, so it adds a little noise."""
        seed = self._seed + self._sentence % MOMENTS
        self._sentence += 1
        noise = np.random.default_rng((seed, 4)).normal(0.0, 12.0, voice.size)
        pcm = _write(voice + noise)
        if self._channel is not None:
            pcm = self._channel(pcm, seed)
        if self.rate == LINE_RATE:
            pcm = to_line(pcm)
        size = self.frame * 2
        return [pcm[at : at + size] for at in range(0, len(pcm), size)]

    def _fade(self, old: bytes, new: bytes) -> bytes:
        up = np.linspace(0.0, 1.0, self.frame)
        return _write(_read(old) * (1.0 - up) + _read(new) * up)

    def silence(self) -> bytes:
        """The next frame while nobody speaks."""
        frame = self._floor[self._next]
        self._next = (self._next + 1) % len(self._floor)
        return frame

    def carry(self, pcm: bytes) -> tuple[list[bytes], list[bytes]]:
        """The sentence as frames, and the frames of echo after it."""
        voice = _read(pcm)
        spoken = math.ceil(voice.size / 320) + 1
        padded = np.zeros((spoken + round(self.TAIL_S * 50)) * 320)
        padded[320 : 320 + voice.size] = voice
        frames = self._frames(padded)
        return frames[:spoken], frames[spoken:]

    def join(self, spoken: list[bytes], tail: list[bytes], before: bytes | None) -> None:
        """Fade in from ``before`` (or the floor) and out to the floor, in place."""
        spoken[0] = self._fade(before or self.silence(), spoken[0])
        tail[-1] = self._fade(tail[-1], self.silence())
