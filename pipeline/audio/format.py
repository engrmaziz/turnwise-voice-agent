"""The only resampler. Downstream stages receive 16 kHz mono PCM16."""

from __future__ import annotations

import struct

import numpy as np


def resample_mono_pcm16(pcm: bytes, src_hz: int, dst_hz: int) -> bytes:
    """Linear interpolation of little-endian int16 mono. Identity when rates match.

    Odd byte length means the buffer is not mono PCM16. Stereo is rejected
    here rather than mixed down in a later stage.
    """
    if src_hz < 1 or dst_hz < 1:
        raise ValueError("sample rates must be >= 1")
    if len(pcm) % 2 != 0:
        raise ValueError("pcm16 byte length must be even")
    if src_hz == dst_hz:
        return pcm
    n_src = len(pcm) // 2
    if n_src == 0:
        return b""
    src = struct.unpack(f"<{n_src}h", pcm)
    n_dst = max(1, round(n_src * dst_hz / src_hz))
    ratio = n_src / n_dst
    out = [0] * n_dst
    last = n_src - 1
    for i in range(n_dst):
        pos = i * ratio
        left = int(pos)
        if left >= last:
            out[i] = src[last]
            continue
        frac = pos - left
        sample = src[left] * (1.0 - frac) + src[left + 1] * frac
        if sample >= 32767.0:
            out[i] = 32767
        elif sample <= -32768.0:
            out[i] = -32768
        else:
            out[i] = round(sample)
    return struct.pack(f"<{n_dst}h", *out)


class PhoneUpsampler:
    """8 kHz to 16 kHz, one frame after another, as if the call were one long sound.

    Drawing straight lines between samples leaves a mirror image of the voice above
    4 kHz. The recognizer reads that as hiss: "cancel" came back as "care for". This
    is a windowed sinc instead. It delays the sound by 2 ms.
    """

    __slots__ = ("_kernel", "_past")

    _TAPS = 63

    def __init__(self) -> None:
        at = np.arange(self._TAPS) - self._TAPS // 2
        kernel = np.sinc(at / 2.0) * np.hamming(self._TAPS)
        # Each output sample uses either the even or the odd taps. Both must add up to one.
        for start in (0, 1):
            kernel[start::2] /= kernel[start::2].sum()
        self._kernel = kernel
        self._past = np.zeros(self._TAPS - 1)

    def push(self, pcm: bytes) -> bytes:
        """Twice as many samples as came in."""
        if len(pcm) % 2 != 0:
            raise ValueError("pcm16 byte length must be even")
        if not pcm:
            return b""
        spread = np.zeros(len(pcm))
        spread[::2] = np.frombuffer(pcm, dtype="<i2")
        joined = np.concatenate([self._past, spread])
        self._past = joined[-self._past.size :]
        out = np.convolve(joined, self._kernel, mode="valid")
        return np.clip(np.rint(out), -32768, 32767).astype("<i2").tobytes()
