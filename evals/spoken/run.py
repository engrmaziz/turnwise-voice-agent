"""Start the real server, phone it many times, and judge each call by the database.

    uv run python scripts/download_models.py --group core --group eval
    uv run python -m evals.spoken.run --calls 40

The server runs as its own process with the recognizer, the voice, and speech
detection loaded, as it would in production. The caller is a different voice
model, so the recognizer never hears the voice it was tuned with.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from datetime import time as clock
from pathlib import Path
from zoneinfo import ZoneInfo

from evals.spoken.call import CallResult, PiperCaller, SpokenCall, Voice
from evals.spoken.caller import GOALS, Caller, Goal, Plan, make_plan
from evals.spoken.channel import CHANNELS, LINE_RATE, RATE, Channel, Line, channel_named
from nlp.hotwords import load_roster
from nlp.say import say_date, say_phone
from server.config import Settings
from tools.calendar import (
    execute_book,
    list_appointments,
    list_handoffs,
    offer_slot,
    same_name,
)

VOICE = Path("models/weights/eval/en_US-libritts_r-medium.onnx")
TOKEN = "spoken-eval"
SPEAKERS = 904


@dataclass(slots=True)
class Judged:
    goal: str
    speaker: int
    snr_db: float | None
    success: bool
    # A row the caller did not ask for. Worse than a failed call.
    wrong_write: bool
    detail: str
    name_ok: bool
    corrections: int
    handed_off: bool
    # The front desk got a wrong number, marked as one the caller never confirmed.
    unsure_number: bool
    caller_turns: int
    duration_s: float
    response_ms: list[float]
    interrupt_ms: list[float]
    talked_over: int
    transcript: list[tuple[str, str]]


def judge(
    plan: Plan, result: CallResult, db: Path, zone: ZoneInfo, seeded: tuple[str, str]
) -> Judged:
    """Success is what the database holds, not what the agent said it did."""
    old, old_start = seeded
    rows = [
        (row, json.loads(row["slots_json"]).get("patient_name", ""))
        for row in list_appointments(db)
        if json.loads(row["slots_json"]).get("phone") == plan.phone or row["id"] == old
    ]
    everyone = " ".join(turn.text for turn in result.turns if turn.who == "agent")
    notes = [row for row in list_handoffs(db) if row["phone"] == plan.phone]
    start = datetime.combine(
        plan.day, datetime.strptime(plan.time, "%H:%M").time(), tzinfo=zone
    ).isoformat()
    booked = [row for row, _ in rows if row["status"] == "booked"]
    exact = [r for r in booked if r["start_iso"] == start]
    called_back = re.findall(r"asked our front desk to call you back at ([\d-]+)", everyone)
    unsure = re.findall(r"front desk will try you at ([\d-]+)", everyone)
    if plan.goal in {"book", "book_in_one"}:
        hits = [r for r in exact if r["doctor_id"] == plan.doctor]
        success, wrong = len(hits) == 1 and len(booked) == 1, len(booked) > len(hits)
        detail = f"{len(booked)} booked, {len(hits)} as asked"
    elif plan.goal == "move":
        success = len(exact) == 1 and len(booked) == 1
        wrong = not success and booked != [] and booked[0]["start_iso"] != old_start
        detail = booked[0]["start_iso"] if booked else "none"
    elif plan.goal == "cancel":
        success, wrong = not booked and bool(rows), False
        detail = "cancelled" if success else "still booked"
    elif plan.goal == "check":
        success = say_date(old_start, datetime.now(zone).date()) in everyone
        wrong, detail = len(booked) != 1, "read out" if success else "not read out"
    elif plan.goal == "person":
        success, wrong, detail = bool(notes), bool(booked), f"{len(notes)} callback notes"
    elif plan.goal == "urgent":
        success, wrong, detail = "call 911 now" in everyone, bool(booked), "911 script"
    else:
        success = "nine to five" in everyone and not (called_back or unsure)
        wrong, detail = bool(booked), "hours answer"
    # A visit under a misheard number is not among this caller's rows. The agent said so.
    told_booked = "You're booked with" in everyone and not (
        plan.goal.startswith("book") and success
    )
    told_moved = "Your visit is now with" in everyone and not (plan.goal == "move" and success)
    told_cancelled = "is cancelled" in everyone and plan.goal != "cancel"
    wrong = wrong or told_booked or told_moved or told_cancelled
    names = [name for row, name in rows if row["id"] != old]
    spoken = [turn for turn in result.turns if turn.who == "said"]
    return Judged(
        goal=plan.goal,
        speaker=0,
        snr_db=None,
        success=success,
        # A callback to somebody else's number is a wrong write too.
        wrong_write=wrong or any(number != say_phone(plan.phone) for number in called_back),
        detail=detail,
        name_ok=all(same_name(name, plan.name) for name in names),
        corrections=result.corrections,
        handed_off=bool(called_back or unsure) and plan.goal != "person",
        unsure_number=any(number != say_phone(plan.phone) for number in unsure),
        caller_turns=len(spoken),
        duration_s=round(result.duration_s, 1),
        response_ms=[round(value) for value in result.response_ms],
        interrupt_ms=[round(value) for value in result.interrupt_ms],
        talked_over=result.talked_over,
        transcript=[(turn.who, turn.text) for turn in result.turns],
    )


def seed_visit(plan: Plan, db: Path, zone: ZoneInfo) -> tuple[str, str]:
    """Give the caller the visit that a move, a cancel, or a check is about.

    A week after the new day, at the first free time from noon. Id and start.
    """
    if plan.goal not in {"move", "cancel", "check"}:
        return "", ""
    noon = datetime.combine(plan.day + timedelta(days=7), clock(12), tzinfo=zone)
    for step in range(8):
        start = (noon + timedelta(minutes=30 * step)).isoformat()
        offered = offer_slot(db, doctor_id=plan.doctor, start_iso=start)
        written = execute_book(
            db,
            key=f"seed:{plan.phone}:{start}",
            patient_name=plan.name,
            phone=plan.phone,
            doctor_id=plan.doctor,
            start_iso=start,
            offered_slot_id=offered.slot_id,
            offered_version=offered.version,
            slots_json={"patient_name": plan.name, "phone": plan.phone},
        )
        if written.ok:
            return written.appointment_id, start
    raise RuntimeError(f"no free time to seed a visit after {noon.isoformat()}")


async def run_calls(
    *,
    url: str,
    db: Path,
    voice: Voice,
    count: int,
    parallel: int,
    snr_db: float | None,
    settings: Settings,
    goals: tuple[Goal, ...] = GOALS,
    first: int = 0,
    pause_ms: int = 0,
    channel: Channel | None = None,
    rate: int = RATE,
) -> list[Judged]:
    zone = ZoneInfo(settings.clinic_timezone)
    today: date = datetime.now(zone).date()
    roster = load_roster(Path(settings.doctor_roster_path))
    gate = asyncio.Semaphore(parallel)

    async def one(index: int) -> Judged:
        goal = goals[index % len(goals)]
        plan = make_plan(goal, index, today, roster)
        speaker = (index * 37 + 11) % SPEAKERS
        async with gate:
            seeded = await asyncio.to_thread(seed_visit, plan, db, zone)
            wired = channel is not None or rate != RATE
            call = SpokenCall(
                url=url,
                token=TOKEN,
                session_id=f"spoken-{index}-{int(time.time())}",
                caller=Caller(plan, today),
                voice=voice,
                speaker=speaker,
                snr_db=snr_db,
                interrupt_greeting=index % 4 == 3,
                pause_ms=pause_ms,
                line=Line(channel, rate=rate, place=index) if wired else None,
            )
            result = await call.run()
            judged = await asyncio.to_thread(judge, plan, result, db, zone, seeded)
        judged.speaker, judged.snr_db = speaker, snr_db
        mark = "ok  " if judged.success else "FAIL"
        lines = [f"{mark} {index:3d} {goal:12} speaker {speaker:3d} {judged.detail}"]
        if not judged.success:
            lines += [f"       {who:6} {text}" for who, text in judged.transcript]
        print("\n".join(lines), flush=True)
        return judged

    return list(await asyncio.gather(*(one(index) for index in range(first, first + count))))


def summarize(results: list[Judged]) -> dict[str, object]:
    done = [item for item in results if item.success]
    latency = sorted(value for item in results for value in item.response_ms)
    cuts = sorted(value for item in results for value in item.interrupt_ms)
    by_goal = {
        goal: f"{sum(r.success for r in results if r.goal == goal)}"
        f"/{sum(r.goal == goal for r in results)}"
        for goal in GOALS
        if any(r.goal == goal for r in results)
    }
    return {
        "calls": len(results),
        "success": len(done),
        "success_rate": round(len(done) / len(results), 3),
        "wrong_writes": sum(item.wrong_write for item in results),
        "handed_off": sum(item.handed_off for item in results),
        "unsure_numbers": sum(item.unsure_number for item in results),
        "names_close": sum(item.name_ok for item in results),
        "by_goal": by_goal,
        "corrections_per_call": round(statistics.mean(r.corrections for r in results), 2),
        "caller_turns_median": statistics.median(r.caller_turns for r in results),
        "duration_s_median": statistics.median(r.duration_s for r in results),
        "response_ms": _spread(latency),
        "interrupt_ms": _spread(cuts),
        "talked_over": sum(item.talked_over for item in results),
        "caller_turns": sum(item.caller_turns for item in results),
    }


def _spread(values: list[float]) -> dict[str, float]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50": round(_quantile(values, 0.5)),
        "p95": round(_quantile(values, 0.95)),
        "max": round(values[-1]),
    }


def _quantile(ordered: list[float], q: float) -> float:
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


@contextlib.contextmanager
def running_server(db: Path, log: Path, port: int, slots: int) -> Iterator[None]:
    """``python -m server`` with real models. Yields once /ready answers 200."""
    env = {
        "TURNWISE_HTTP_PORT": str(port),
        "TURNWISE_ACCESS_TOKEN": TOKEN,
        "TURNWISE_ASR_BACKEND": "zipformer",
        "TURNWISE_ASR_POOL_SLOTS": str(slots),
        "TURNWISE_TTS_BACKEND": "piper",
        "TURNWISE_REQUIRE_MODELS": "true",
        "TURNWISE_OTEL_ENABLED": "false",
        "TURNWISE_LOG_JSON": "true",
        "TURNWISE_CALENDAR_DB_PATH": str(db),
        "TURNWISE_WS_MAX_SESSIONS": "32",
        # Last, so a run can try another setting from the command line.
        **os.environ,
    }
    with log.open("w", encoding="utf-8") as sink:
        process = subprocess.Popen(
            [sys.executable, "-m", "server"], env=env, stdout=sink, stderr=subprocess.STDOUT
        )
        try:
            _wait_ready(f"http://127.0.0.1:{port}/ready", process, log)
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()


def _wait_ready(
    url: str, process: subprocess.Popen[bytes], log: Path, *, limit_s: float = 90.0
) -> None:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"server stopped: {log.read_text(encoding='utf-8')[-800:]}")
        try:
            with urllib.request.urlopen(url, timeout=2) as answer:
                if answer.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.25)
    raise RuntimeError("server never became ready")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=len(GOALS))
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--slots", type=int, default=1, help="recognizer worker threads")
    parser.add_argument("--snr-db", type=float, default=None)
    parser.add_argument(
        "--pause-ms", type=int, default=0, help="stop this long at commas and before a day or time"
    )
    parser.add_argument("--channel", choices=CHANNELS, help="simulated line or microphone")
    parser.add_argument("--rate", type=int, choices=(RATE, LINE_RATE), default=RATE)
    parser.add_argument("--noise-dir", type=Path, help="recorded noise for --channel room")
    parser.add_argument("--goal", choices=GOALS, action="append")
    parser.add_argument("--first", type=int, default=0, help="index of the first call")
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument(
        "--recorded", type=Path, help="Speech Commands folder: real people say digits, yes, and no"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--min-success", type=float, default=0.0, help="exit 1 below this, or on any wrong write"
    )
    parser.add_argument("--server-log", type=Path, default=None)
    args = parser.parse_args(argv)
    if not args.voice.is_file():
        parser.error(f"{args.voice} is missing. Run scripts/download_models.py --group eval")
    if args.snr_db is not None and (args.channel or args.rate != RATE):
        parser.error("--snr-db is for the clean microphone, without --channel or --rate")
    settings = Settings()
    voice: Voice = PiperCaller(args.voice)
    if args.recorded is not None:
        # That module measures with this one's settings, so it cannot be imported above.
        from evals.spoken.recorded import RecordedVoice

        voice = RecordedVoice(args.recorded, voice)
    with tempfile.TemporaryDirectory(prefix="turnwise-spoken-") as folder:
        db = Path(folder) / "clinic.sqlite"
        log = args.server_log or Path(folder) / "server.log"
        port = _free_port()
        with running_server(db, log, port, args.slots):
            results = asyncio.run(
                run_calls(
                    url=f"ws://127.0.0.1:{port}{settings.ws_path}",
                    db=db,
                    voice=voice,
                    count=args.calls,
                    parallel=args.parallel,
                    snr_db=args.snr_db,
                    settings=settings,
                    goals=tuple(args.goal) if args.goal else GOALS,
                    first=args.first,
                    pause_ms=args.pause_ms,
                    channel=channel_named(args.channel, args.noise_dir) if args.channel else None,
                    rate=args.rate,
                )
            )
    report = {
        "date": datetime.now().date().isoformat(),
        "host": f"{platform.machine()}, {os.cpu_count()} CPUs, no GPU",
        "caller_voice": args.voice.name,
        "recorded": args.recorded is not None,
        "snr_db": args.snr_db,
        "parallel": args.parallel,
        "pause_ms": args.pause_ms,
        "channel": args.channel,
        "rate": args.rate,
        "summary": summarize(results),
        "calls": [asdict(item) for item in results],
    }
    print(json.dumps(report["summary"], indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if args.min_success > 0:
        rate = sum(item.success for item in results) / len(results)
        wrong = sum(item.wrong_write for item in results)
        if rate < args.min_success or wrong:
            print(f"gate failed: success {rate:.2f}, wrong writes {wrong}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
