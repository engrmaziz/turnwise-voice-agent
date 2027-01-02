"""Recordings of real people through the same recognizer, parsers, and dialogue as a call.

    uv run python -m evals.spoken.recorded answers --folder speech_commands --out answers.json
    uv run python -m evals.spoken.recorded numbers --folder speech_commands --out numbers.json
    uv run python -m evals.spoken.recorded openings --folder minds --out openings.json
    uv run python -m evals.spoken.recorded accents --folder edacc --out accents.json

- ``answers``: "yes" and "no", one clip a speaker, from Speech Commands v2 (CC BY 4.0).
- ``numbers``: ten-digit numbers and area codes, each from one speaker's own clips of the
  digits. Joined digits are not continuous speech: nobody runs one word into the next, and
  each digit is said as if it stood alone. It tests real voices and microphones, not how
  people really read out a number.
- ``openings``: MInDS-14 (CC BY 4.0), people telling a bank why they phoned, as the first
  sentence to the clinic. Nobody there has an emergency or wants a visit, so a warning or a
  booking is a mistake. The whole clip is one turn, though a real call may cut it at a pause.
- ``accents``: word error rate on EdAcc (CC BY-SA 4.0), real conversations.

The last two read a folder of 16 kHz mono wav files with a ``list.json``: a list of
``{"file", "id", "group", "text"}``, where ``id`` is the speaker, or the clip if no speaker
is known. Every id is in "dev" or "test" by its hash. Rules are written from dev, so single
mistakes are listed for dev only, unless ``--show-test`` asks for the rest afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import tempfile
import wave
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import TypedDict
from zoneinfo import ZoneInfo

import numpy as np
import structlog
from numpy.typing import NDArray

from dialogue.slots import BOOKING_INTENTS
from evals.spoken.call import RATE, Voice
from evals.spoken.caller import make_plan
from evals.spoken.entities import (
    Phrase,
    number_reader_from,
    recognizer_from,
    transcribe,
    understood,
    with_room,
)
from evals.spoken.urgent import outcome
from evals.text_call import TextCall
from nlp.fold import fold_spoken
from nlp.grounding import split_phone
from nlp.hotwords import hotwords_for, load_roster
from nlp.urgent import keyword_list
from nlp.yes_no import read_answer
from pipeline.stages.asr import settle_number
from pipeline.stages.dialogue import _one_digit_short, _part_of_number
from server.config import Settings

DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
ANSWERS = ("yes", "no")
SPLITS = ("dev", "test")
_HESITATION = frozenset("uh um er erm ah mm hm hmm mhm mm-hmm".split())
_WINDOW = RATE // 100
_LOUD_PEAK = 10000.0


class Clip(TypedDict):
    """One row of ``list.json``."""

    file: str
    id: str
    group: str
    text: str


@dataclass(frozen=True, slots=True)
class Item:
    split: str
    group: str
    id: str
    said: str
    heard: str
    got: str


def split_of(speaker: str) -> str:
    """The same half every time, whatever else is measured."""
    return SPLITS[hashlib.sha256(speaker.encode()).digest()[0] % 2]


def words_of(text: str, *, hesitations: bool = True) -> list[str]:
    """Lower case, without punctuation or marks such as ``<LAUGH>``."""
    plain = re.sub(r"<[^>]*>", " ", text).lower().replace("\u2019", "'")
    found = [word.strip("'") for word in re.findall(r"[a-z0-9']+", plain)]
    kept = ["okay" if word == "ok" else word for word in found if word]
    return kept if hesitations else [word for word in kept if word not in _HESITATION]


def word_errors(said: Sequence[str], heard: Sequence[str]) -> tuple[int, int]:
    """Fewest words to change, drop, or add to turn one into the other, and those added."""
    row = [(count, count) for count in range(len(heard) + 1)]
    for at, word in enumerate(said, start=1):
        above, row = row, [(at, 0)]
        for index, other in enumerate(heard, start=1):
            changed, dropped, added = above[index - 1], above[index], row[-1]
            row.append(
                min(
                    (changed[0] + (word != other), changed[1]),
                    (dropped[0] + 1, dropped[1]),
                    (added[0] + 1, added[1] + 1),
                )
            )
    return row[-1]


def spoken_groups(text: str) -> list[list[str]]:
    """The words to play when a sentence is only digits or only an answer, else nothing."""
    groups = [
        [word for word in re.findall(r"[a-z']+", part) if word != "please"]
        for part in re.split(r"[,.]", text.lower())
    ]
    words = [word for group in groups for word in group]
    known = any(all(word in kind for word in words) for kind in (DIGITS, ANSWERS))
    return [group for group in groups if group] if words and known else []


def trim(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """Cut the room before and after the word, however noisy that room is."""
    count = samples.size // _WINDOW
    if count < 3:
        return samples
    level = np.sqrt(np.mean(samples[: count * _WINDOW].reshape(count, _WINDOW) ** 2, axis=1))
    floor = float(np.quantile(level, 0.1))
    loud = np.nonzero(level > floor + 0.06 * (float(level.max()) - floor))[0]
    if loud.size == 0:
        return samples
    # The first sound of "six" and the last of "yes" are quiet, so leave some room.
    first, last = max(0, int(loud[0]) - 5), min(count, int(loud[-1]) + 6)
    return samples[first * _WINDOW : last * _WINDOW]


class SpeechCommands:
    """Which speaker recorded which word, and the clips."""

    def __init__(self, folder: Path) -> None:
        self._clips: dict[str, dict[str, list[Path]]] = {}
        for word in (*DIGITS, *ANSWERS):
            by_speaker: dict[str, list[Path]] = {}
            for path in sorted((folder / word).glob("*.wav")):
                by_speaker.setdefault(path.name.split("_")[0], []).append(path)
            self._clips[word] = by_speaker

    def speakers(self, words: Iterable[str], split: str) -> list[str]:
        """Everyone in this half who said all the words, in a fixed mixed order."""
        everyone = set.intersection(*(set(self._clips[word]) for word in words))
        return sorted(item for item in everyone if split_of(item) == split)

    def most_digits(self, split: str) -> dict[str, list[str]]:
        """People who recorded six to nine of the ten digits, and which, in a fixed mixed order."""
        said: dict[str, list[str]] = {}
        for word in DIGITS:
            for speaker in self._clips[word]:
                said.setdefault(speaker, []).append(word)
        some = [item for item, words in said.items() if 6 <= len(words) < len(DIGITS)]
        some = [item for item in some if split_of(item) == split]
        some.sort(key=lambda item: hashlib.sha256(item.encode()).digest())
        return {item: said[item] for item in some}

    def clip(self, speaker: str, word: str, take: int = 0) -> NDArray[np.float64]:
        takes = self._clips[word][speaker]
        return read_wav(takes[take % len(takes)])

    def say(
        self, speaker: str, groups: Sequence[Sequence[str]], rng: np.random.Generator
    ) -> NDArray[np.float64]:
        """The speaker's clips in a row: a short gap between words, a longer one between groups."""
        parts: list[NDArray[np.float64]] = []
        takes: Counter[str] = Counter()
        for group in groups:
            for at, word in enumerate(group):
                if parts:
                    gap = rng.uniform(0.08, 0.25) if at else rng.uniform(0.3, 0.6)
                    parts.append(np.zeros(int(gap * RATE)))
                parts.append(_fade(trim(self.clip(speaker, word, takes[word]))))
                takes[word] += 1
        return np.concatenate(parts)


class RecordedVoice:
    """Real clips for digits and answers. The synthetic voice says everything else.

    "Yes, please" is a plain "yes" here. A quiet speaker is raised, as a phone does.
    """

    def __init__(self, folder: Path, other: Voice) -> None:
        self._clips = SpeechCommands(folder)
        self._people = self._clips.speakers((*DIGITS, *ANSWERS), "test")
        self._other = other

    def speak(self, text: str, speaker: int) -> bytes:
        groups = spoken_groups(text)
        if not groups:
            return self._other.speak(text, speaker)
        who = self._people[speaker % len(self._people)]
        samples = self._clips.say(who, groups, np.random.default_rng([speaker, len(text)]))
        peak = float(np.abs(samples).max()) or 1.0
        return to_pcm(samples * max(1.0, _LOUD_PEAK / peak))


def read_wav(path: Path) -> NDArray[np.float64]:
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path} is not 16 kHz mono PCM16")
        raw = source.readframes(source.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64)


def to_pcm(samples: NDArray[np.float64]) -> bytes:
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def _fade(samples: NDArray[np.float64]) -> NDArray[np.float64]:
    """No click where a noisy clip begins and ends."""
    size = min(_WINDOW, samples.size // 2)
    ramp = np.linspace(0.0, 1.0, size)
    out = samples.copy()
    out[:size] *= ramp
    out[samples.size - size :] *= ramp[::-1]
    return out


class Ear:
    """The recognizer, with what it heard kept in a file.

    A changed parser can then be measured again without listening again.
    """

    def __init__(self, settings: Settings, kept: Path | None) -> None:
        self._settings = settings
        self._kept = kept
        self._heard: dict[str, str] = {}
        if kept is not None and kept.is_file():
            self._heard = json.loads(kept.read_text(encoding="utf-8"))
        self._recognizer = recognizer_from(settings)
        self._reader = number_reader_from(settings)
        self._roster = load_roster(Path(settings.doctor_roster_path))

    def hear(self, name: str, pcm: bytes, slot: str) -> str:
        key = f"{slot}:{name}"
        if key not in self._heard:
            hot = hotwords_for(
                slot,
                clinic_name=self._settings.clinic_name,
                doctors=self._roster,
                always=keyword_list(self._settings),
            )
            heard = transcribe(self._recognizer, pcm, tuple(hot))
            if self._reader is not None and slot == "phone":
                heard = settle_number(heard, self._reader(pcm), self._settings)
            self._heard[key] = heard
        return self._heard[key]

    def save(self) -> None:
        if self._kept is not None:
            self._kept.write_text(json.dumps(self._heard, indent=0) + "\n", encoding="utf-8")


def answers(folder: Path, count: int, ear: Ear, first: int = 0) -> list[Item]:
    """``count`` speakers for each word in each half."""
    clips = SpeechCommands(folder)
    items: list[Item] = []
    for split in SPLITS:
        for word in ANSWERS:
            for index, speaker in enumerate(clips.speakers((word,), split)[first : first + count]):
                pcm = with_room(to_pcm(clips.clip(speaker, word)), None, index)
                heard = ear.hear(f"{word}:{speaker}", pcm, "confirm")
                items.append(Item(split, word, speaker, word, heard, read_answer(heard)))
    return items


def numbers(
    folder: Path, count: int, ear: Ear, settings: Settings, first: int = 0, others: int = 0
) -> list[Item]:
    """One number and its area code for each of ``count`` speakers in each half.

    ``others`` adds people who recorded only some of the digits. Their number is made of those.
    """
    clips = SpeechCommands(folder)
    roster = load_roster(Path(settings.doctor_roster_path))
    today = datetime.now(ZoneInfo(settings.clinic_timezone)).date()
    items: list[Item] = []
    for split in SPLITS:
        chosen = clips.speakers(DIGITS, split)[first : first + count]
        said = [
            (index, speaker, make_plan("book", index, today, roster).phone, "")
            for index, speaker in enumerate(chosen, start=first)
        ]
        some = list(clips.most_digits(split).items())[:others]
        said += [
            (at, who, own_number(who, words), ", others") for at, (who, words) in enumerate(some)
        ]
        for index, speaker, phone, group in said:
            groups = [[DIGITS[int(d)] for d in part] for part in (phone[:3], phone[3:6], phone[6:])]
            rng = np.random.default_rng(index)
            for kind, parts in (("whole", groups), ("area code", groups[:1])):
                want = phone if kind == "whole" else phone[:3]
                pcm = with_room(to_pcm(clips.say(speaker, parts, rng)), None, index)
                heard = ear.hear(f"{want}:{speaker}", pcm, "phone")
                if kind == "whole":
                    got = understood(Phrase("phone", "", "phone", want), heard, settings, roster)
                else:
                    got = area_code(heard, want)
                items.append(Item(split, f"{kind}{group}", speaker, want, heard, got))
    return items


def own_number(speaker: str, words: Sequence[str]) -> str:
    """Ten digits out of those this person recorded, the same ones every time."""
    digits = [str(DIGITS.index(word)) for word in words]
    pick = random.Random(speaker)
    return pick.choice([item for item in digits if item not in "01"]) + "".join(
        pick.choice(digits) for _ in range(9)
    )


def area_code(heard: str, want: str) -> str:
    """The three digits kept, or "asked" when the agent would offer the right ones.

    The same steps as the dialogue takes when it asks for a number in parts.
    """
    found, _ = split_phone(fold_spoken(heard), asked=True)
    got = _part_of_number(heard, found, len(want))
    if len(got) == len(want):
        return got
    return "asked" if want in _one_digit_short(heard, len(want)) else ""


def result_of(item: Item) -> str:
    """A wrong number is worse than none: none is asked again at once."""
    if item.got == item.said:
        return "right"
    return item.got if item.got == "asked" else "wrong" if item.got else "not understood"


def load_clips(folder: Path, per_group: int, only: Sequence[str]) -> list[Clip]:
    """As many clips from every group, picked by hash so that the choice never changes."""
    rows: list[Clip] = json.loads((folder / "list.json").read_text(encoding="utf-8"))
    rows.sort(key=lambda row: hashlib.sha256(row["file"].encode()).digest())
    taken: Counter[str] = Counter()
    kept: list[Clip] = []
    for row in rows:
        if (only and row["group"] not in only) or not words_of(row["text"]):
            continue
        if per_group == 0 or taken[row["group"]] < per_group:
            taken[row["group"]] += 1
            kept.append(row)
    return kept


def listened(folder: Path, rows: Sequence[Clip], ear: Ear) -> list[tuple[Clip, str]]:
    return [
        (
            row,
            ear.hear(
                row["file"], with_room(to_pcm(read_wav(folder / row["file"])), None, at), "greet"
            ),
        )
        for at, row in enumerate(rows)
    ]


async def opening(heard: str, db: Path) -> tuple[str, str]:
    """What the agent answers to a first sentence, and the request it took it for."""
    call = TextCall(db, seed=False)
    reply = await call.run(heard.lower())
    return outcome(reply), call.dialogue.machine.state.intent or ""


def openings(heard: Sequence[tuple[Clip, str]]) -> list[Item]:
    items: list[Item] = []
    with tempfile.TemporaryDirectory(prefix="turnwise-") as folder:
        db = Path(folder) / "clinic.sqlite"
        for row, text in heard:
            kind, intent = asyncio.run(opening(text, db)) if text else ("nothing", "")
            got = f"{kind}, {intent}" if intent in BOOKING_INTENTS else kind
            items.append(Item(split_of(row["id"]), row["group"], row["id"], row["text"], text, got))
    return items


def error_rates(items: Sequence[Item]) -> dict[str, dict[str, float | int]]:
    """Word error rate for each group and half, with and without "uh" and "um".

    Many MInDS-14 transcripts stop before the caller does, and every word after that counts
    as added. ``_added`` says how many of the errors are such words.
    """
    table: dict[str, dict[str, float | int]] = {}
    names = [(split, group) for split in SPLITS for group in _groups(items)]
    for split, group in [*names, *((split, "all") for split in SPLITS)]:
        chosen = [i for i in items if i.split == split and group in {i.group, "all"}]
        if not chosen:
            continue
        row: dict[str, float | int] = {"clips": len(chosen)}
        for name, keep in (("wer", True), ("wer_without_um", False)):
            pairs = [
                (words_of(i.said, hesitations=keep), words_of(i.heard, hesitations=keep))
                for i in chosen
            ]
            words = sum(len(said) for said, _ in pairs)
            found = [word_errors(said, got) for said, got in pairs]
            errors = sum(total for total, _ in found)
            row |= {
                name: round(errors / words, 4),
                f"{name}_errors": errors,
                f"{name}_added": sum(added for _, added in found),
                f"{name}_words": words,
            }
        table[f"{split}, {group}"] = row
    return table


def counted(items: Sequence[Item], results: Sequence[str]) -> dict[str, dict[str, int]]:
    pairs = list(zip(items, results, strict=True))
    return {
        f"{split}, {group}": dict(
            Counter(found for i, found in pairs if (i.split, i.group) == (split, group))
        )
        for split in SPLITS
        for group in _groups(items)
    }


def _groups(items: Sequence[Item]) -> list[str]:
    return list(dict.fromkeys(item.group for item in items))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("answers", "numbers", "openings", "accents"))
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--speakers", type=int, default=100, help="in each half")
    parser.add_argument("--first", type=int, default=0, help="skip this many speakers")
    parser.add_argument(
        "--others", type=int, default=0, help="numbers: people who recorded only some digits"
    )
    parser.add_argument("--per-group", type=int, default=0, help="clips a group, 0 for all")
    parser.add_argument("--group", action="append", default=[])
    parser.add_argument("--heard", type=Path, default=None, help="file that keeps what was heard")
    parser.add_argument("--show-test", action="store_true", help="only once the rules are final")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    settings = Settings()
    ear = Ear(settings, args.heard)
    report: dict[str, object] = {"part": args.part}
    if args.part in {"answers", "numbers"}:
        items = (
            answers(args.folder, args.speakers, ear, args.first)
            if args.part == "answers"
            else numbers(args.folder, args.speakers, ear, settings, args.first, args.others)
        )
        results = [result_of(item) for item in items]
        plain = {"right"}
    else:
        rows = load_clips(args.folder, args.per_group, args.group)
        heard = listened(args.folder, rows, ear)
        if args.part == "openings":
            items = openings(heard)
            # Everyone who was not understood is told about 911, before the menu.
            plain = {"nothing", "told"}
        else:
            items = [
                Item(
                    split_of(r["id"]),
                    r["group"],
                    r["id"],
                    r["text"],
                    text,
                    "misheard" if word_errors(words_of(r["text"]), words_of(text))[0] else "",
                )
                for r, text in heard
            ]
            plain = {""}
        results = [item.got for item in items]
        report["word_error_rate"] = error_rates(items)
    ear.save()
    if args.part != "accents":
        report["counts"] = counted(items, results)
    print(json.dumps(report, indent=2))
    report["listed"] = [
        {**asdict(item), "result": found}
        for item, found in zip(items, results, strict=True)
        if found not in plain and (args.show_test or item.split == "dev")
    ]
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
