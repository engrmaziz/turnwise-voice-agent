"""The FAQ answers with its own text or says it does not know."""

from pathlib import Path

import pytest

from server.config import Settings
from tools.faq import load_chunks, retrieve

CHUNKS = load_chunks(Path("data/faq.md"))
MIN_SCORE = Settings().faq_min_score


@pytest.mark.parametrize(
    ("question", "heading"),
    [
        ("what are your hours", "Hours"),
        ("are you open on saturday", "Hours"),
        ("where are you located", "Location"),
        ("is there parking", "Location"),
        ("do you take walk ins", "Walk-ins"),
        ("do i need a referral", "Referral"),
    ],
)
def test_a_known_question_gets_its_section(question: str, heading: str) -> None:
    hit = retrieve(question, CHUNKS, min_score=MIN_SCORE)
    assert hit is not None
    chunk = next(item for item in CHUNKS if item.chunk_id == hit.chunk_id)
    assert chunk.heading == heading
    assert hit.reply == chunk.text


@pytest.mark.parametrize(
    "question",
    [
        "do you take my insurance",
        "how much does a visit cost",
        "can you prescribe antibiotics",
        "zyzzyva xylophone",
        "",
    ],
)
def test_an_unknown_question_is_refused(question: str) -> None:
    assert retrieve(question, CHUNKS, min_score=MIN_SCORE) is None


def test_keywords_are_never_spoken() -> None:
    assert all("Keywords" not in chunk.text and "[" not in chunk.text for chunk in CHUNKS)
