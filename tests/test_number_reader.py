"""The second listen for phone numbers: its grammar, its features, and when it has a say."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from models.number_reader import (
    DIGIT_WORDS,
    Floats,
    NumberGrammar,
    NumberReader,
    features,
    load_reader,
    spoken_number,
)
from pipeline.stages.asr import settle_number
from server.config import Settings

_MODEL = Path("models/weights/parakeet/model.int8.onnx")
_TOKENS = Path("models/weights/parakeet/tokens.txt")
_PIECES = ["\u2581f", "\u2581F", "our", "ive", "i", "ve", "\u2581one", "\u2581no", "e", "\u2581x"]


def _tokens() -> list[str]:
    """Every letter, so that each word can be spelled, and a few longer pieces."""
    letters = [chr(code) for code in range(ord("a"), ord("z") + 1)]
    starts = [f"\u2581{letter}" for letter in [*letters, *(item.upper() for item in letters)]]
    return list(dict.fromkeys(["<unk>", "'", ",", *_PIECES, *letters, *starts, "<blk>"]))


def _scores(*frames: dict[str, float]) -> Floats:
    """Log scores for each frame. What is not named is very unlikely."""
    tokens = _tokens()
    rows = np.full((len(frames), len(tokens)), -20.0, dtype=np.float32)
    for row, frame in zip(rows, frames, strict=True):
        for piece, score in frame.items():
            row[tokens.index(piece)] = score
    return rows


_BLANK = {"<blk>": -0.01}


def test_a_lone_letter_becomes_the_digit_it_came_from() -> None:
    grammar = NumberGrammar(_tokens())
    heard = _scores({"\u2581F": -0.1}, {"<blk>": -0.4, "ive": -1.5}, _BLANK, {"\u2581one": -0.1})
    words, loss = grammar.read(heard)
    assert words == ["five", "one"]
    assert loss == pytest.approx(1.1, abs=0.01)
    assert spoken_number(words, loss) == "FIVE ONE"


def test_the_same_word_twice_needs_a_pause_between() -> None:
    grammar = NumberGrammar(_tokens())
    one = {"\u2581one": -0.1}
    assert grammar.read(_scores(one, one))[0] == ["one"]
    assert grammar.read(_scores(one, _BLANK, one))[0] == ["one", "one"]


def test_words_around_a_number_are_kept() -> None:
    grammar = NumberGrammar(_tokens())
    heard = _scores({"\u2581no": -0.1}, {",": -0.1}, {"\u2581f": -0.1}, {"our": -0.1}, _BLANK)
    assert spoken_number(*grammar.read(heard)) == "NO FOUR"


def test_something_else_is_no_number() -> None:
    grammar = NumberGrammar(_tokens())
    heard = _scores({"\u2581x": -0.1}, {"\u2581one": -0.1}, {"\u2581x": -0.1})
    assert spoken_number(*grammar.read(heard)) == ""
    assert spoken_number(["yes"], 0.0) == ""
    assert spoken_number([], 0.0) == ""


def test_loudness_does_not_change_the_features() -> None:
    sound = np.random.default_rng(1).normal(0.0, 0.1, 16000).astype(np.float32)
    rows = features(sound)
    assert rows.shape == (100, 80)
    assert float(np.abs(rows - features(sound * np.float32(0.3))).mean()) < 0.01


def test_an_emergency_is_not_replaced_by_digits() -> None:
    settings = Settings()
    assert settle_number("FOR PAUL", "FOUR FOUR", settings) == "FOUR FOUR"
    assert settle_number("FOR PAUL", "", settings) == "FOR PAUL"
    assert settle_number("I HAVE CHEST PAIN", "I ONE", settings) == "I HAVE CHEST PAIN"


async def test_a_late_or_broken_reader_has_no_say() -> None:
    def broken(_pcm: bytes) -> str:
        raise RuntimeError("no")

    reader = NumberReader(read=broken, timeout_s=1.0)
    assert await reader.read(bytes(32000)) == ""
    reader.close()
    reader = NumberReader(read=lambda _pcm: "ONE", timeout_s=1.0)
    assert await reader.read(bytes(32000)) == "ONE"
    assert await reader.read(bytes(100)) == "", "too short to be a word"
    reader.close()
    assert await NumberReader.unavailable().read(bytes(32000)) == ""


@pytest.mark.skipif(not _MODEL.is_file(), reason="number model not on this checkout")
def test_the_real_model_hears_no_number_in_silence() -> None:
    read = load_reader(_MODEL, _TOKENS, threads=1)
    assert read(bytes(32000)) == ""


def test_every_digit_can_be_spelled() -> None:
    assert set(DIGIT_WORDS) <= set(NumberGrammar(_tokens()).words)
