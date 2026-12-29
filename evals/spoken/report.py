"""Write docs/results/spoken_calls.md from the runs beside it, so no number is typed by hand.

uv run python -m evals.spoken.report
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from evals.spoken.run import Judged, summarize

FOLDER = Path("docs/results")
RUNS = (
    ("Quiet line, 2 calls at once", "spoken_clean.json"),
    ("Noisy room (15 dB), 2 calls at once", "spoken_15db.json"),
    ("Loud room (10 dB), 2 calls at once", "spoken_10db.json"),
    ("Quiet line, 4 calls at once", "spoken_parallel_4.json"),
    ("Quiet line, 6 calls at once", "spoken_parallel_6.json"),
    ("Quiet line, a 600 ms pause in every sentence", "spoken_pause.json"),
)
# The same callers and sentences, phoned to the version before and the version after.
PAIRS = (
    ("Quiet line", "spoken_before_clean.json", "spoken_clean.json"),
    ("Loud room (10 dB)", "spoken_before_10db.json", "spoken_10db.json"),
    ("A 600 ms pause in every sentence", "spoken_before_pause.json", "spoken_pause.json"),
)
KINDS = {
    "name": "Name, close enough to find the visit",
    "phone": "Ten-digit number, all of it",
    "doctor": "Doctor",
    "date": "Day",
    "time": "Time",
    "yes": '"Yes"',
    "no": '"No"',
    "book": "Asks to book",
    "reschedule": "Asks to move",
    "cancel": "Asks to cancel",
    "urgent": "Emergency",
}

INTRO = """# Spoken calls

A synthetic caller phones the real server over the real socket, listens, answers, and corrects
wrong readbacks. The database decides whether the call did what the caller wanted. Each call
has another voice, out of 904, and another name, number, doctor, day, and time. None of these
calls was used to fix the agent, though some of the voices had been heard in earlier ones.

Machine: {host}. Date: {date}. One process, one recognizer thread.

## Whole calls

| Run | Did what was asked | Wrong writes | Reply starts, median | 95th percentile | Stops |
|---|---|---|---|---|---|
"""

EXPLAIN = """
- **Did what was asked:** the right visit is booked, moved, or cancelled, the visit or the
  hours were read out, the emergency line was given, or a callback request has the right number.
- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Reply starts** counts from the last sound the caller made. It includes the
  200 to 2000 ms the agent waits to be sure the caller has finished.
- **Stops** is how long the agent keeps talking when it is interrupted, median. It wants
  250 ms of speech and a recognized word first, so a cough does not silence it.
"""

LIMITS = """
## What this does not show

The caller is a clean synthetic voice with white noise added. There are no accents beyond the
training set, no phone line, no second person talking, and no caller who rambles. Real callers
will do worse. The callers also run on the same machine as the server, so they take part of the
CPU that the parallel runs measure.

Transcripts of every call are in the `spoken_*.json` files. Run it yourself with `make spoken`,
`make entities`, and `make urgent`.
"""


def main() -> int:
    runs = [(label, json.loads((FOLDER / name).read_text("utf-8"))) for label, name in RUNS]
    entities = json.loads((FOLDER / "spoken_entities.json").read_text("utf-8"))
    first = runs[0][1]
    text = INTRO.format(host=first["host"], date=first["date"])
    for label, run in runs:
        found = run["summary"]
        cut = found["interrupt_ms"].get("p50")
        text += (
            f"| {label} | {found['success']} of {found['calls']} | {found['wrong_writes']} "
            f"| {found['response_ms']['p50']} ms | {found['response_ms']['p95']} ms "
            f"| {f'{cut} ms' if cut else 'none interrupted'} |\n"
        )
    before, after = (
        json.loads((FOLDER / name).read_text("utf-8"))
        for name in ("spoken_before_urgent.json", "spoken_urgent.json")
    )
    text += EXPLAIN + _pairs() + _failures(runs) + _entities(entities) + _urgent(before, after)
    text += LIMITS
    (FOLDER / "spoken_calls.md").write_text(text, encoding="utf-8")
    return 0


def _failures(runs: list[tuple[str, dict[str, Any]]]) -> str:
    lines = [
        f"- {label}: {call['goal'].replace('_', ' ')}, {call['detail']}. "
        + ("The caller was handed to a person." if call["handed_off"] else "Not handed over.")
        for label, run in runs
        for call in run["calls"]
        if not call["success"] or call["wrong_write"]
    ]
    return "\n### Calls that failed\n\n" + ("\n".join(lines) or "None.") + "\n"


def _entities(reports: list[dict[str, Any]]) -> str:
    quiet, noisy = reports[0]["exact"], reports[1]["exact"]
    rows = [f"| {name} | {quiet[k]} | {noisy[k]} |" for k, name in KINDS.items() if k in quiet]
    head = (
        "\n## Single answers\n\nOne phrase at a time through the recognizer and the parsers, "
        "with no chance to repeat.\n\n| Said | Quiet | Noisy (15 dB) |\n|---|---|---|\n"
    )
    return head + "\n".join(rows) + "\n"


def _urgent(before: dict[str, Any], after: dict[str, Any]) -> str:
    rows = ""
    for group, label in (
        ("listed", "24 sentences with phrases from the agent's own list"),
        ("unseen", "28 sentences from public warning-sign lists, not used on the rules"),
        ("everyday", "24 everyday sentences, where the right answer is no alarm"),
    ):
        for version, report in (("before", before), ("after", after)):
            found = Counter(item["outcome"] for item in report["heard"] if item["group"] == group)
            rows += (
                f"| {label} | {version} | {found['script']} | {found['asked']} | {found['told']} "
                f"| {found['nothing']} |\n"
            )
    return (
        "\n## Emergencies, by what the agent says first\n\n"
        "Each sentence opens a call, in eight voices, half of them in a noisy room (15 dB).\n\n"
        "| Sentences | Version | Call 911 or 988 now | Asks if it is an emergency "
        "| Says what to do in an emergency, then the menu | None of these |\n"
        "|---|---|---|---|---|---|\n" + rows + "\n"
        "No word list covers every way to describe an emergency: the unseen sentences are mostly "
        "caught because the agent mentions 911 whenever it cannot place what was said. The price "
        "is that many everyday sentences hear that one line too. A caller who gets it still has "
        "to act on it, and in the middle of a booking an unplaced sentence only repeats the "
        "question unless a warning word is in it.\n"
    )


def _pairs() -> str:
    text = (
        "\n### Before and after, on the same calls\n\n"
        "The earlier version is commit 3b6327d. Same callers, voices, and requests.\n\n"
        "| Run | Version | Did what was asked | Wrong writes | Reply starts, median "
        "| 95th percentile | Agent spoke before the caller was done |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    for label, *names in PAIRS:
        reports = [json.loads((FOLDER / name).read_text("utf-8"))["calls"] for name in names]
        count = min(map(len, reports))
        for version, calls in zip(("before", "after"), reports, strict=True):
            found = summarize([Judged(**call) for call in calls[:count]])
            delay = found["response_ms"]
            assert isinstance(delay, dict)
            text += (
                f"| {label} | {version} | {found['success']} of {count} | {found['wrong_writes']} "
                f"| {delay['p50']} ms | {delay['p95']} ms "
                f"| {found['talked_over']} of {found['caller_turns']} turns |\n"
            )
    return text


if __name__ == "__main__":
    raise SystemExit(main())
