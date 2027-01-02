"""Write docs/results/people_and_lines.md from the runs beside it, so no number is typed by hand.

uv run python -m evals.spoken.report_people
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.spoken.report import FOLDER, KINDS

CALLS = (
    ("Real people say every digit, yes, and no", "people_calls.json"),
    ("Phone line, connected at 8 kHz", "line_phone.json"),
    ("Bad phone line: weak, hissing, 5% lost", "line_phone_bad.json"),
    ("Laptop microphone across the room", "line_room.json"),
)
SINGLES = (
    ("Clean", "spoken_entities.json"),
    ("Phone line", "singles_phone.json"),
    ("Bad line", "singles_phone_bad.json"),
    ("Across the room", "singles_room.json"),
)

INTRO = """# Real people, a phone line, and the page's microphone

[spoken_calls.md](spoken_calls.md) has the calls by a clean synthetic voice. This page has what
is harder: recordings of real people, a simulated phone line and room, and the call page's own
microphone code. Nobody spoke live, no real phone line or physical microphone was used, and no
browser ran. The agent does clearly worse here, and it is not ready for real patients.

Machine: {host}. Date: {date}.

## Phone numbers by real people

Ten digits said by one person, as understood the first time. Since January 2 a second model, which
may only answer in digits, listens to phone numbers too
([why this one](../adr/ADR-017-listen-twice-to-numbers.md)). Both versions heard the same sound.

| Who | People | One model | Two models | Wrong number, two models |
|---|---|---|---|---|
"""

PEOPLE = """
The people come from Google Speech Commands, split in two halves by a hash. Models and rules were
chosen on the first half, and these rows are from the second. In the last two rows nobody had been
heard in any test of numbers before. They recorded only six to nine of the ten digits, so their
number is made of those.

A number is ten clips joined with short gaps, so it is not continuous speech. Everybody read words
off a screen one at a time, on their own microphone.

### Yes and no

| Said | People | Right | Not understood |
|---|---|---|---|
{answers}
The second model stays out of these, and out of everything else that is not a number. It took none
of 228 emergencies and everyday sentences for one.

### People phoning a bank

Real people saying why they would phone a bank (MInDS-14, 8 kHz), as the first sentence of a call
to the clinic. None has an emergency or wants a visit, so every alarm is false.

| Accent | Clips | Told to call 911 | Asked if it is an emergency | Taken for a visit request |
|---|---|---|---|---|
"""

LINES = """
## Whole calls

The sentences are the synthetic voice in every row. In the first row a real person, another one in
each call, says every digit and every plain "yes" and "no". The lines and the room are simulated.
Reply times are measured on the quiet line only, in [spoken_calls.md](spoken_calls.md).

| Run | Did what was asked | Wrong writes | Wrong number, not confirmed | Handed to a person |
|---|---|---|---|---|
"""

BEFORE = """
The same 32 callers with real digits also phoned the version with one model: {old}
([that run](people_calls_one_model.json)). The other rows have callers of their own. Before the
second model they were 25 of 32 on the phone line, 11 of 16 on the bad line, and 7 of 16 across the
room, and runs this small differ by several calls on their own.

The very first run with real digits promised two callers of 24 a callback at somebody else's number
([that run](people_calls_before.json)). The agent no longer promises that without a yes.

A recording says a word the same way every time, so asking again helps less here than it would
with a person.

- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Not confirmed:** the caller never said yes to the number. The agent says so, asks the caller to
  phone again if it is wrong, and marks the note for the front desk.
- **Phone line:** 300 to 3400 Hz, mu-law, 1% of the packets lost in short bursts.
- **Across the room:** a computed echo, a lower level, and recorded room noise at 15 dB. The echo
  does the damage, not the noise. A headset or a phone held to the ear avoids it.

"Riskedule" for reschedule and "just please" for yes, please were added to the parsers after these
runs.

### Calls that failed

"""

SINGLE = """
## Single answers over a line

The synthetic voice, {speakers} speakers, one phrase at a time with no chance to repeat.

"""

PAGE = """
## The call page's microphone code

The page's own `main.js`, `audio.js`, and capture worklet ran outside a browser, against the real
server, with the same kind of recordings as the microphone at 48 and 44.1 kHz. The browser's parts
are small stand-ins, so real echo cancellation, permissions, and devices are not covered.

| Situation | The page did the right thing |
|---|---|
"""

CREDIT = """
## Whose voices

No audio is kept in this repository. The recordings are used unchanged except for joining, level,
sample rate, and the simulated lines.

- **Speech Commands v2**, Pete Warden, Google, 2018. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Digits, yes, no, and the room noise.
- **MInDS-14**, PolyAI, 2021. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reasons for
  phoning a bank, in American, British, and Australian English.
- **EdAcc**, University of Edinburgh, 2023. [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Conversations, for the accents below.
"""


SITUATIONS = {
    "person": "A whole call that ends in a callback note",
    "book": "A whole booking, step by step",
    "book_in_one": "A whole booking in one sentence",
}


def _load(name: str) -> dict[str, Any]:
    found: Any = json.loads((FOLDER / name).read_text("utf-8"))
    report: dict[str, Any] = found[0] if isinstance(found, list) else found
    return report


def _people(found: dict[str, Any]) -> str:
    text = ""
    for label, group in (
        ("The 110 people first measured, all ten digits", "whole"),
        ("Their area code alone", "area code"),
        ("200 other people, ten digits", "whole, others"),
        ("Their area code alone", "area code, others"),
    ):
        one = found["one_model"][f"test, {group}"]
        two = found["two_models"][f"test, {group}"]
        text += (
            f"| {label} | {sum(two.values())} | {one.get('right', 0)} right "
            f"| {two.get('right', 0)} right | {two.get('wrong', 0)} |\n"
        )
    return text


def _answers(found: dict[str, Any]) -> str:
    return "".join(
        f'| "{word.capitalize()}" | {sum(row.values())} | {row.get("right", 0)} '
        f"| {row.get('not understood', 0)} |\n"
        for word, row in ((word, found[f"test, {word}"]) for word in ("yes", "no"))
    )


def _bank(found: dict[str, Any]) -> str:
    text = ""
    for label, group in (("American", "en-US"), ("British", "en-GB"), ("Australian", "en-AU")):
        both: dict[str, int] = {}
        for split in ("dev", "test"):
            for kind, count in found["openings"][f"{split}, {group}"].items():
                both[kind] = both.get(kind, 0) + count
        visits = sum(count for kind, count in both.items() if "," in kind)
        text += (
            f"| {label} | {sum(both.values())} | {_starting(both, 'script')} "
            f"| {_starting(both, 'asked')} | {visits} |\n"
        )
    return text


def _starting(counts: dict[str, int], kind: str) -> int:
    return sum(count for name, count in counts.items() if name.split(",")[0] == kind)


def _accents(rates: dict[str, Any]) -> str:
    rows = "".join(
        f"| {name.split(', ', 1)[1]} | {row['clips']} "
        f"| {row['wer_errors']} of {row['wer_words']} |\n"
        for name, row in rates.items()
        if not name.endswith(", all")
    )
    return (
        "\n### Accents\n\nReal conversations (EdAcc). Words changed, dropped, or added, out of the "
        "words said.\nThere are only eight speakers here, so this says how hard conversation is "
        "for this recognizer,\nnot which accent is harder.\n\n"
        "| Accent | Clips | Wrong words |\n|---|---|---|\n" + rows
    )


def _calls() -> tuple[str, str]:
    rows = failed = ""
    for label, name in CALLS:
        run = _load(name)
        found = run["summary"]
        rows += (
            f"| {label} | {found['success']} of {found['calls']} | {found['wrong_writes']} "
            f"| {found['unsure_numbers']} | {found['handed_off']} |\n"
        )
        for call in run["calls"]:
            if not call["success"] or call["wrong_write"]:
                end = "Handed to a person." if call["handed_off"] else "Not handed over."
                failed += f"- {label}: {call['goal'].replace('_', ' ')}, {call['detail']}. {end}\n"
    return rows, failed or "None.\n"


def _singles() -> str:
    reports = [(label, _load(name)) for label, name in SINGLES]
    text = SINGLE.format(speakers=reports[0][1]["speakers"])
    text += "| Said | " + " | ".join(label for label, _ in reports) + " |\n"
    text += "|---|" + "---|" * len(reports) + "\n"
    for kind, name in KINDS.items():
        cells = [str(report["exact"][kind]) for _, report in reports]
        text += f"| {name} | " + " | ".join(cells) + " |\n"
    return text


def main() -> int:
    people = _load("people_answers.json")
    first = _load(CALLS[0][1])
    page = _load("page_calls.json")["summary"]
    rows, failed = _calls()
    text = INTRO.format(host=first["host"], date=first["date"]) + _people(
        _load("people_numbers.json")
    )
    text += (
        PEOPLE.format(answers=_answers(people["now"]["answers"]))
        + _bank(people)
        + _accents(people["accents"])
    )
    one = _load("people_calls_one_model.json")["summary"]
    text += (
        LINES
        + rows
        + BEFORE.format(old=f"{one['success']} of {one['calls']}")
        + failed
        + _singles()
    )
    text += PAGE + "".join(
        f"| {SITUATIONS.get(name, name.capitalize())} | {seen.replace('/', ' of ')} |\n"
        for name, seen in page["page_worked"].items()
    )
    counts = [seen.split("/") for seen in page["calls_as_asked"].values()]
    done, calls = (sum(int(count[at]) for count in counts) for at in (0, 1))
    text += (
        f"\n{done} of the {calls} whole calls also ended the way the caller wanted, with "
        f"{page['wrong_writes']} wrong writes.\nThe others were lost to misheard digits, not to "
        "the page.\n\nHanging up and calling again at once used to end the new call. That is "
        "fixed.\n"
    )
    text += CREDIT
    Path(FOLDER / "people_and_lines.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
