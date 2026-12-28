"""Local markdown FAQ. Score is token overlap until an ADR adds embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from nlp.fold import fold_spoken

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    (
        "a an and any are at be by can clinic could do doe doctor for from get have how i if in "
        "is it just know like me my need of on or our please so some tell that the there thi to "
        "um uh up want was we what when which who will with would you your turnwise hi hello "
        "question ask asking wondering calling about im id"
    ).split()
)


@dataclass(frozen=True, slots=True)
class FaqChunk:
    chunk_id: str
    heading: str
    text: str
    # From a "Keywords:" line: how callers ask. Used to match, never spoken.
    keywords: str = ""


@dataclass(frozen=True, slots=True)
class FaqHit:
    chunk_id: str
    score: float
    reply: str


def load_chunks(path: Path) -> list[FaqChunk]:
    if not path.is_file():
        return []
    chunks: list[FaqChunk] = []
    for section in re.split(r"^# ", path.read_text(encoding="utf-8"), flags=re.MULTILINE)[1:]:
        heading, *lines = section.splitlines()
        keywords = [line[9:] for line in lines if line.startswith("Keywords:")]
        body = [line.strip() for line in lines if not line.startswith("Keywords:")]
        chunks.append(
            FaqChunk(
                chunk_id=f"faq-{len(chunks) + 1:02d}",
                heading=heading.strip(),
                text=" ".join(body).strip(),
                keywords=" ".join(keywords).strip(),
            )
        )
    return chunks


def token_overlap(query: str, document: str) -> float:
    """Share of the query's meaningful words that the document contains."""
    asked = _content_words(query)
    if not asked:
        return 0.0
    return len(asked & _content_words(document)) / len(asked)


def retrieve(query: str, chunks: list[FaqChunk], *, min_score: float) -> FaqHit | None:
    """Best chunk at or above ``min_score``. The answer is the chunk's own text, unchanged."""
    best: FaqHit | None = None
    for chunk in chunks:
        # With keywords, the answer's own words do not count: "take" in "we take
        # walk-ins" says nothing about "do you take my insurance".
        topic = chunk.keywords or chunk.text
        score = token_overlap(query, f"{chunk.heading} {topic}")
        if score < min_score:
            continue
        if best is None or score > best.score:
            best = FaqHit(chunk_id=chunk.chunk_id, score=score, reply=chunk.text)
    return best


def _content_words(text: str) -> set[str]:
    """Drop words that say nothing about the topic, and fold plurals."""
    words = _TOKEN.findall(fold_spoken(text).replace("'", ""))
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word for word in words} - _STOP
