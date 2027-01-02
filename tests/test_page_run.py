"""The parts of evals.page.run that need neither models nor Node."""

from __future__ import annotations

import random
import wave
from pathlib import Path

import numpy as np
import pytest

from evals.page.run import MIC_RATES, RATE, WORDS, People, _first_number, upsample


def _tone(
    hz: float, seconds: float, rate: int = RATE
) -> np.ndarray[tuple[int], np.dtype[np.int16]]:
    at = np.arange(int(rate * seconds)) / rate
    return (8000 * np.sin(2 * np.pi * hz * at)).astype(np.int16)


def _record(root: Path, word: str, person: str, hz: float) -> None:
    """A one-second clip with 0.3 s of sound in the middle, as the dataset has them."""
    clip = np.zeros(RATE, dtype=np.int16)
    clip[5000 : 5000 + RATE * 3 // 10] = _tone(hz, 0.3)
    (root / word).mkdir(exist_ok=True)
    with wave.open(str(root / word / f"{person}_nohash_0.wav"), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(clip.tobytes())


@pytest.fixture
def people(tmp_path: Path) -> People:
    for index, word in enumerate(WORDS):
        _record(tmp_path, word, "ada", 300.0 + 50 * index)
    _record(tmp_path, "yes", "only-yes", 300.0)
    return People(tmp_path)


def test_only_people_who_said_every_word_can_call(people: People) -> None:
    assert people.names == ["ada"]


def test_recorded_words_are_real_and_anything_else_is_not(people: People) -> None:
    take = random.Random(1)
    one = people.say("Yes.", "ada", take)
    number = people.say("seven four six, five five five, zero one six six.", "ada", take)
    assert one is not None and number is not None
    assert people.say("Yes, please.", "ada", take) == one
    assert 0.55 < len(one) / 2 / RATE < 0.65
    # Ten words, and a quarter of a second after each group but the last.
    assert len(number) == 10 * len(one) + 2 * RATE // 4 * 2
    assert people.say("No. My number is one two.", "ada", take) is not None
    assert people.say("No. The time is ten.", "ada", take) is None
    assert people.say("My name is Ada Lovelace.", "ada", take) is None


@pytest.mark.parametrize("rate", MIC_RATES)
def test_upsampling_keeps_the_sound(rate: int) -> None:
    out = np.frombuffer(upsample(_tone(1000, 0.5).tobytes(), rate), dtype=np.int16)
    wanted = _tone(1000, 0.5, rate)
    assert abs(len(out) - len(wanted)) <= 1
    middle = slice(rate // 50, -rate // 50)
    assert np.max(np.abs(out[: len(wanted)][middle].astype(int) - wanted[middle])) < 20


@pytest.mark.parametrize(
    ("answer", "right"),
    [
        ("We will call you back at 746-555-0166. Is that right?", True),
        ("We will call you back at 746-555-0165. Is that right?", False),
        ("Sorry, what is your area code?", False),
    ],
)
def test_the_first_number_is_judged_by_what_is_read_back(answer: str, right: bool) -> None:
    said = ("person", "seven four six, five five five, zero one six six.")
    assert _first_number([said, ("caller", "SEVEN"), ("agent", answer)], "7465550166") is right
    assert _first_number([("agent", answer)], "7465550166") is None
