"""Write docs/results/spoken_calls.md from the runs beside it, so no number is typed by hand.

uv run python -m evals.spoken.report
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FOLDER = Path("docs/results")
RUNS = (
    ("Quiet line, 2 calls at once", "spoken_clean.json"),
    ("Noisy room (15 dB), 2 calls at once", "spoken_15db.json"),
    ("Loud room (10 dB), 2 calls at once", "spoken_10db.json"),
    ("Quiet line, 4 calls at once", "spoken_parallel_4.json"),
    ("Quiet line, 6 calls at once", "spoken_parallel_6.json"),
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
    urgent = json.loads((FOLDER / "spoken_urgent.json").read_text("utf-8"))
    text += EXPLAIN + _failures(runs) + _entities(entities) + _urgent(urgent) + LIMITS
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


def _urgent(report: dict[str, Any]) -> str:
    caught = report["caught"]
    rows = "\n".join(
        f"| {miss['said']} | {miss['heard'].lower()} | "
        f"{'noisy' if miss['snr_db'] is not None else 'quiet'} |"
        for miss in report["misses"]
    )
    return (
        "\n## Emergencies, one sentence each\n\n"
        "Twenty-four urgent sentences in sixteen voices each. "
        f"Recognized as urgent: {caught['quiet']} on a quiet line and "
        f"{caught['15 dB']} in a noisy room, on the first try. The misses:\n\n"
        f"| Said | Heard | Room |\n|---|---|---|\n{rows}\n\n"
        "After a miss the agent asks what the caller needs, so they can say it again. These "
        "misses are why a person has to stay reachable.\n\n"
        "The rules behind this table were widened after the whole calls above were measured. "
        "Nothing else in the agent changed in between. Some of the voices had been heard before.\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
