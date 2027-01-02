"""The pure helpers of the evaluation with recordings of real people."""

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from evals.spoken.recorded import (
    ANSWERS,
    DIGITS,
    Item,
    RecordedVoice,
    area_code,
    error_rates,
    load_clips,
    result_of,
    split_of,
    spoken_groups,
    trim,
    word_errors,
    words_of,
)


def test_a_speaker_is_always_in_the_same_half() -> None:
    halves = [split_of(f"speaker-{index}") for index in range(400)]
    assert halves == [split_of(f"speaker-{index}") for index in range(400)]
    assert 160 < halves.count("dev") < 240


def test_marks_case_and_punctuation_do_not_count() -> None:
    assert words_of("<LAUGH> Well, OK. It\u2019s 'fine' <DTMF>") == ["well", "okay", "it's", "fine"]
    assert words_of("UM I UH THINK SO", hesitations=False) == ["i", "think", "so"]


@pytest.mark.parametrize(
    ("said", "heard", "errors"),
    [
        ("a b c", "a b c", (0, 0)),
        ("a b c", "a x c", (1, 0)),
        ("a b c", "a c", (1, 0)),
        ("a b", "a b c d", (2, 2)),
        ("a b", "", (2, 0)),
        ("", "a", (1, 1)),
    ],
)
def test_word_errors(said: str, heard: str, errors: tuple[int, int]) -> None:
    assert word_errors(said.split(), heard.split()) == errors


@pytest.mark.parametrize(
    ("text", "groups"),
    [
        ("Four six three, five five five.", [["four", "six", "three"], ["five", "five", "five"]]),
        ("Yes, please.", [["yes"]]),
        ("No.", [["no"]]),
        ("No. The day is Friday.", []),
        ("No, that's all. Thank you.", []),
        ("Please.", []),
        ("", []),
    ],
)
def test_only_digits_or_an_answer_are_played_from_recordings(
    text: str, groups: list[list[str]]
) -> None:
    assert spoken_groups(text) == groups


def test_trim_keeps_the_word_and_a_little_room() -> None:
    noise = np.random.default_rng(0).normal(0.0, 40.0, 16000)
    noise[6000:9000] += 4000.0 * np.sin(np.arange(3000) / 5.0)
    kept = trim(noise)
    assert 3000 < kept.size < 3000 + 2500
    assert np.abs(kept).max() == np.abs(noise).max()


def test_an_area_code_is_kept_offered_or_asked_again() -> None:
    assert area_code("FOUR SIX THREE", "463") == "463"
    assert area_code("SIX THREE", "663") == "asked"
    assert area_code("HELLO THERE", "463") == ""


def test_a_wrong_number_is_not_the_same_as_none() -> None:
    results = [result_of(Item("dev", "g", "s", "463", "", got)) for got in ("463", "462", "")]
    assert results == ["right", "wrong", "not understood"]


def test_word_error_rate_is_over_all_words_of_a_group() -> None:
    items = [
        Item("dev", "GB", "a", "one two three", "one two", ""),
        Item("dev", "GB", "b", "um four", "four", ""),
    ]
    row = error_rates(items)["dev, GB"]
    assert (row["wer_errors"], row["wer_words"], row["wer"]) == (2, 5, 0.4)
    assert (row["wer_without_um_errors"], row["wer_without_um_words"]) == (1, 4)


def test_every_group_gives_as_many_clips(tmp_path: Path) -> None:
    rows = [
        {"file": f"{at}.wav", "id": str(at), "group": "ab"[at % 2], "text": text}
        for at, text in enumerate(["hi"] * 9 + ["<LAUGH>"])
    ]
    (tmp_path / "list.json").write_text(json.dumps(rows), encoding="utf-8")
    kept = load_clips(tmp_path, 3, ())
    assert sorted(row["group"] for row in kept) == ["a", "a", "a", "b", "b", "b"]
    assert len(load_clips(tmp_path, 0, ("b",))) == 4


class _Synthetic:
    def speak(self, text: str, speaker: int) -> bytes:
        return b"synthetic"


def test_one_real_speaker_says_the_digits_and_a_model_the_rest(tmp_path: Path) -> None:
    person = next(f"p{at}" for at in range(99) if split_of(f"p{at}") == "test")
    tone = (3000 * np.sin(np.arange(8000) / 5.0)).astype("<i2").tobytes()
    for word in (*DIGITS, *ANSWERS):
        (tmp_path / word).mkdir()
        with wave.open(str(tmp_path / word / f"{person}_nohash_0.wav"), "wb") as sink:
            sink.setnchannels(1)
            sink.setsampwidth(2)
            sink.setframerate(16000)
            sink.writeframes(tone)
    voice = RecordedVoice(tmp_path, _Synthetic())
    assert voice.speak("I'd like a visit.", 3) == b"synthetic"
    assert voice.speak("Yes, please.", 3) == voice.speak("Yes.", 3) != b"synthetic"
    assert len(voice.speak("One two.", 3)) > 2 * len(tone)
