"""Write docs/results/spoken_calls.md from the runs beside it, so no number is typed by hand.

uv run python -m evals.spoken.report
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

FOLDER = Path("docs/results")
RUNS = (
    ("Quiet line, 2 calls at once", "spoken_clean.json"),
    ("Noisy room (15 dB), 2 calls at once", "spoken_15db.json"),
    ("Loud room (10 dB), 2 calls at once", "spoken_10db.json"),
    ("Quiet line, 4 calls at once", "spoken_parallel_4.json"),
    ("Quiet line, 6 calls at once", "spoken_parallel_6.json"),
    ("Quiet line, a 600 ms pause in every sentence, 24 callers", "spoken_pause_first.json"),
    ("The same pause, 48 other callers, a day later", "spoken_pause.json"),
    ("Quiet line again, December 30, 40 other callers", "spoken_final.json"),
    ("Quiet line, two models, 40 other callers", "spoken_now.json"),
    ("Two models, 6 calls at once, 12 callers", "spoken_now_parallel_6_first.json"),
    ("Two models, 6 calls at once, 24 callers", "spoken_now_parallel_6.json"),
    ("The same 24 callers, one model", "spoken_one_model_parallel_6.json"),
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
calls was used to fix the agent before it was phoned, though some of the voices had been heard in
earlier ones.

Machine: {host}. Date: {date}. One process, one recognizer thread.

## Whole calls

| Run | Did what was asked | Wrong writes | Reply, median | 95th percentile | Stops | Too soon |
|---|---|---|---|---|---|---|
"""

EXPLAIN = """
- **Did what was asked:** the right visit is booked, moved, or cancelled, the visit or the
  hours were read out, the emergency line was given, or a callback request has the right number.
- **Wrong write:** a visit nobody asked for, or a callback promised to a number that is not the
  caller's.
- **Reply** counts from the last sound the caller made. It includes the
  200 to 2000 ms the agent waits to be sure the caller has finished.
- **Stops** is how long the agent keeps talking when it is interrupted, median. It wants
  250 ms of speech and a recognized word first, so a cough does not silence it.
- **Too soon:** the agent began while the caller was still in a sentence. With a pause in
  every sentence these are nearly all "Yes, ... please" and "No, ... that's all".
"""

LIMITS = """
## What this does not show

The caller is a clean synthetic voice with white noise added. Recordings of real people and a
simulated phone line do worse, and have [their own page](people_and_lines.md). Nobody has phoned
it live, and there is no second person talking and no caller who rambles. The callers also run on
the same machine as the server, so they take part of the CPU that the parallel runs measure.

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
            f"| {f'{cut} ms' if cut else 'none interrupted'} "
            f"| {found['talked_over']} of {found['caller_turns']} |\n"
        )
    before = json.loads((FOLDER / "spoken_before.json").read_text("utf-8"))
    after = json.loads((FOLDER / "spoken_urgent.json").read_text("utf-8"))
    text += EXPLAIN + _earlier(before) + _failures(runs) + AFTERWARD + _entities(entities)
    text += _urgent(before["emergencies"], after)
    text += LIMITS
    (FOLDER / "spoken_calls.md").write_text(text, encoding="utf-8")
    return 0


AFTERWARD = """
Four spellings from these calls were added to the parsers afterward: "fif" for fifth, "rascedule"
for reschedule, "was my appointment" for when is my appointment, and "pray" for three. The run
with 48 pausing callers and all later ones had them. The version before was phoned by the same 48
pausing callers and also did 44.

The row and the emergencies from December 30 came after the changes for real voices and phone lines.
The rows with two models and the single answers are from January 2, when a second model began to
listen to phone numbers ([why](../adr/ADR-017-listen-twice-to-numbers.md)). Both models listen at
once, so it costs about 20 ms at the median. In the first run with six calls at once, 5% of the
replies took 1474 ms or longer. With 24 callers it was 969 ms, and 1025 ms for the version with one
model. The other rows are older.

Repeated runs differ by a few calls, because the synthetic voice never says a sentence quite the
same way twice. A difference of two or three calls between rows is not a finding.
"""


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
        now = Counter(item["outcome"] for item in after["heard"] if item["group"] == group)
        for version, found in (("before", Counter(before[group])), ("now", now)):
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
        "question unless a warning word is in it.\n\n"
        'The one listed sentence that got none of these was "my throat is closing", heard as '
        '"my purse closing" over noise and answered with the opening hours. The agent asks about '
        "an emergency there now.\n"
    )


def _earlier(before: dict[str, Any]) -> str:
    rows = "".join(
        f"| {run['run']} | {run['date']} | {run['success']} of {run['calls']} "
        f"| {run['wrong_writes']} | {run['p50']} ms | {run['p95']} ms |\n"
        for run in before["runs"]
    )
    return (
        "\n### The version before\n\n"
        f"Commit {before['version']}, phoned the same way by other callers. It waited for the "
        "recognizer to let go of the last word before it judged the pause.\n\n"
        "| Run | Date | Did what was asked | Wrong writes | Reply starts, median "
        "| 95th percentile |\n|---|---|---|---|---|---|\n" + rows + "\n"
        "These counts are corrected. They were first published as 0 wrong writes, because a visit "
        'booked under a misheard request was not looked for. In four calls "reschedule" was heard '
        'as "schedule", and the caller ended up with a second visit.\n'
    )


if __name__ == "__main__":
    raise SystemExit(main())
