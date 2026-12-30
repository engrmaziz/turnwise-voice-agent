"""Call the real server through the call page's own code, with recordings as the microphone.

    uv run python -m evals.page.run --people path/to/speech_commands_v2

The page's main.js, audio.js, and capture-worklet.js run in Node, on the stand-ins in
browser.mjs. There is no browser, no microphone, and no echo in it. Yes, no, and every digit
are recordings of real people from Google Speech Commands v2 (CC BY 4.0), one person per call.
The dataset has no sentences, so a synthetic voice says those.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import re
import statistics
import tempfile
import time
import wave
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt

from evals.spoken.call import AGENT_DONE_S, CallResult, PiperCaller, Turn, Voice, _trim
from evals.spoken.caller import _DIGITS, Caller, Goal, make_plan
from evals.spoken.run import SPEAKERS, TOKEN, VOICE, _free_port, judge, running_server, seed_visit
from nlp.hotwords import load_roster
from nlp.say import say_phone
from server.config import Settings

RATE = 16000
MIC_RATES = (48000, 44100)
WORDS = ("yes", "no", *_DIGITS)
# A call still going after this long is hung up on, and counts as one not done.
LIMIT_S = 180.0
PAGE = Path(__file__).with_name("page.mjs")
_READ_BACK = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")
_ASKED_AGAIN = re.compile(r"area code|next three|last four|was that|digits|what number", re.I)

Samples = npt.NDArray[np.float64]


class People:
    """One person's own recordings of single words, joined into what they would say."""

    def __init__(self, root: Path) -> None:
        self._clips: dict[str, dict[str, list[Path]]] = {}
        for word in WORDS:
            for path in sorted((root / word).glob("*_nohash_*.wav")):
                self._clips.setdefault(path.name.split("_")[0], {}).setdefault(word, []).append(
                    path
                )
        # Nobody is picked by ear: anyone who recorded all twelve words may be called.
        self.names = sorted(name for name, clips in self._clips.items() if len(clips) == len(WORDS))
        random.Random(7).shuffle(self.names)

    def say(self, words: str, person: str, take: random.Random) -> bytes | None:
        """The words in this person's voice, or None if they never recorded one of them."""
        plain = words.lower().replace("my number is ", "").removesuffix(", please.")
        spoken = [group.split() for group in re.split(r"[,.]", plain) if group.strip()]
        if not all(word in WORDS for group in spoken for word in group):
            return None
        breath = bytes(RATE // 4 * 2)
        return breath.join(
            b"".join(_word(take.choice(self._clips[person][word])) for word in group)
            for group in spoken
        )


def _word(path: Path) -> bytes:
    """The spoken part of a one-second clip, with 150 ms of its own room on each side.

    A tighter cut loses the start of "four" and "five" and the end of "six" and "eight".
    """
    with wave.open(str(path)) as clip:
        if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path} is not 16 kHz mono PCM16")
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)
    step = RATE // 100
    blocks = samples[: len(samples) // step * step].astype(np.float64).reshape(-1, step)
    level = np.sqrt(np.mean(blocks**2, axis=1))
    floor = float(np.percentile(level, 10))
    loud = np.nonzero(level > max(floor * 3.0, float(level.max()) * 0.08))[0]
    if loud.size == 0:
        return samples.tobytes()
    first, last = max(0, int(loud[0]) - 15), int(loud[-1]) + 16
    return samples[first * step : last * step].tobytes()


def upsample(pcm: bytes, rate: int) -> bytes:
    """16 kHz to the microphone's rate through the spectrum, so nothing above 8 kHz is added."""
    pad = RATE // 10
    samples: Samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    # A whole number of 10 ms steps, which is a whole number of samples at every rate used.
    padded = np.pad(samples, (pad, pad + -len(samples) % (RATE // 100)))
    length = len(padded) * rate // RATE
    spectrum = np.zeros(length // 2 + 1, dtype=np.complex128)
    source = np.fft.rfft(padded)
    spectrum[: len(source)] = source
    out = np.fft.irfft(spectrum, length) * (length / len(padded))
    edge = pad * rate // RATE
    out = out[edge : edge + len(samples) * rate // RATE]
    return np.clip(np.round(out), -32768, 32767).astype("<i2").tobytes()


@dataclass(slots=True)
class PageRun:
    """What one scenario did."""

    scenario: str
    rate: int
    person: str = ""
    # What the page did wrong. Empty when it passed.
    problems: list[str] = field(default_factory=list)
    # For whole calls: the database holds what was asked, or something nobody asked for.
    success: bool | None = None
    wrong_write: bool = False
    detail: str = ""
    # Number of caller turns in a real person's voice, and in the synthetic one.
    real_turns: int = 0
    synthetic_turns: int = 0
    # The ten-digit number, as first heard in the real voice.
    number_first_try: bool | None = None
    response_ms: list[int] = field(default_factory=list)
    flushes: list[dict[str, Any]] = field(default_factory=list)
    close_code: int | None = None
    cut_ms: int | None = None
    transcript: list[tuple[str, str]] = field(default_factory=list)

    def expect(self, holds: bool, otherwise: str) -> None:
        if not holds:
            self.problems.append(otherwise)


class Page:
    """The call page in a Node process: speak into it, press its buttons, read its screen."""

    def __init__(self, port: int, rate: int, folder: Path, *, token: str, aec: bool) -> None:
        self._options = {"host": f"127.0.0.1:{port}", "token": token, "rate": rate, "aec": aec}
        self._rate = rate
        self._folder = folder
        self._process: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._changed = asyncio.Event()
        self.events: list[dict[str, Any]] = []
        self.playing = False
        self.speaking = False
        self.quiet_since = 0.0

    async def __aenter__(self) -> Page:
        self._process = await asyncio.create_subprocess_exec(
            "node",
            str(PAGE),
            json.dumps(self._options),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *_: object) -> None:
        assert self._process is not None and self._reader is not None
        if self._process.returncode is None:
            await self._send({"do": "leave"})
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except TimeoutError:
                self._process.kill()
                await self._process.wait()
        await self._reader

    async def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        async for line in self._process.stdout:
            event = json.loads(line)
            if event["event"] == "playing":
                self.playing = event["on"]
                self.quiet_since = time.monotonic()
            elif event["event"] == "speaking":
                self.speaking = event["on"]
            self.events.append(event)
            self._changed.set()

    async def _send(self, command: dict[str, str]) -> None:
        assert self._process is not None and self._process.stdin is not None
        self._process.stdin.write(json.dumps(command).encode() + b"\n")
        await self._process.stdin.drain()

    async def press(self, button: str) -> None:
        await self._send({"do": "press", "id": button})

    async def say(self, pcm: bytes) -> None:
        path = self._folder / f"{id(self)}-{len(self.events)}.pcm"
        path.write_bytes(await asyncio.to_thread(upsample, pcm, self._rate))
        self.speaking = True
        await self._send({"do": "say", "path": str(path)})

    async def look(self) -> dict[str, Any]:
        since = len(self.events)
        await self._send({"do": "look"})
        seen = await self.wait("look", since=since)
        return seen or {}

    async def wait(
        self,
        kind: str,
        *,
        since: int = 0,
        limit_s: float = 10.0,
        where: Callable[[dict[str, Any]], bool] = lambda _: True,
    ) -> dict[str, Any] | None:
        """The first such event from ``since`` on, now or within ``limit_s``."""
        end = time.monotonic() + limit_s
        while True:
            self._changed.clear()
            for event in self.events[since:]:
                if event["event"] == kind and where(event):
                    return event
            left = end - time.monotonic()
            if left <= 0:
                return None
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=left)
            except TimeoutError:
                return None

    def status(self) -> str:
        shown = [event["text"] for event in self.events if event["event"] == "status"]
        return str(shown[-1]) if shown else ""


@dataclass(slots=True)
class Bench:
    port: int
    db: Path
    log: Path
    folder: Path
    people: People
    voice: Voice
    settings: Settings

    def page(self, rate: int, *, token: str = TOKEN, aec: bool = True) -> Page:
        return Page(self.port, rate, self.folder, token=token, aec=aec)

    async def full_call(self, goal: Goal, index: int, *, interrupt: bool = False) -> PageRun:
        """A whole call, held by the scripted caller and judged by the database."""
        zone = ZoneInfo(self.settings.clinic_timezone)
        today = datetime.now(zone).date()
        roster = load_roster(Path(self.settings.doctor_roster_path))
        # Not the numbers that evals.spoken uses.
        plan = make_plan(goal, 5000 + index, today, roster)
        caller = Caller(plan, today)
        run = PageRun(goal, MIC_RATES[index % 2], self.people.names[index % len(self.people.names)])
        seeded = await asyncio.to_thread(seed_visit, plan, self.db, zone)
        take, speaker = random.Random(index), (index * 37 + 11) % SPEAKERS
        started, result = time.monotonic(), CallResult()

        async def reply(heard: str) -> None:
            words = caller.reply(heard)
            if words is None:
                return
            pcm = self.people.say(words, run.person, take)
            real = pcm is not None
            if pcm is None:
                pcm = _trim(await asyncio.to_thread(self.voice.speak, words, speaker))
            run.real_turns += real
            run.synthetic_turns += not real
            result.turns.append(Turn("said", words, time.monotonic() - started))
            run.transcript.append(("person" if real else "synthetic", words))
            await page.say(pcm)

        async with self.page(run.rate) as page:
            await page.press("start")
            read, pending, sounded = 0, [], False
            if interrupt:
                await page.wait("playing", where=lambda event: event["on"])
                await asyncio.sleep(1.2)
                read = len(page.events)
                _add_lines(run, result, page.events, started)
                await reply("How can I help you?")
            while time.monotonic() - started < LIMIT_S:
                fresh, read = page.events[read:], len(page.events)
                _add_lines(run, result, fresh, started)
                for event in fresh:
                    if event["event"] == "line" and event["who"] == "agent":
                        pending.append(event["text"])
                    if event["event"] == "flush":
                        pending.clear()
                if any(event["event"] == "close" for event in fresh):
                    break
                sounded = bool(pending) and (sounded or page.playing)
                quiet = not page.playing and time.monotonic() - page.quiet_since >= AGENT_DONE_S
                if sounded and quiet and not page.speaking:
                    heard, pending, sounded = " ".join(pending), [], False
                    await reply(heard)
                await asyncio.sleep(0.02)
            closed = await page.wait("close", limit_s=0.5)
            if closed is None:
                await page.press("stop")
            after = await page.look()
            result.duration_s = time.monotonic() - started
            run.response_ms = _responses(page.events)
            run.flushes = [event for event in page.events if event["event"] == "flush"]
            status = page.status()
        judged = await asyncio.to_thread(judge, plan, result, self.db, zone, seeded)
        run.detail = judged.detail
        run.number_first_try = _first_number(run.transcript, plan.phone)
        run.success, run.wrong_write = judged.success, judged.wrong_write
        if closed is None:
            run.detail += f", hung up after {LIMIT_S:.0f} s"
        else:
            run.close_code, run.cut_ms = closed["code"], closed["cut_ms"]
        run.expect(status == "Call ended.", f"the page says {status!r}")
        run.expect(_released(after), f"the page did not let go: {after}")
        return run

    async def talk_over(self, index: int, *, aec: bool) -> PageRun:
        """A real person says five digits over the greeting."""
        run = PageRun(
            "talk over the greeting" if aec else "talk over it without echo cancellation",
            MIC_RATES[index % 2],
            self.people.names[-1 - index],
            real_turns=1,
        )
        words = "Three five two, eight one."
        pcm = self.people.say(words, run.person, random.Random(index))
        assert pcm is not None
        async with self.page(run.rate, aec=aec) as page:
            await page.press("start")
            await page.wait("playing", where=lambda event: event["on"])
            await asyncio.sleep(1.2)
            await page.say(pcm)
            flush = await page.wait("flush", limit_s=3.0)
            if aec:
                run.expect(flush is not None, "the greeting was never cut")
            else:
                run.expect(flush is None, "the greeting was cut by what may be its own echo")
                run.expect("Wear headphones" in page.status(), "the page gives no warning")
            if flush is not None:
                run.flushes = [flush]
                run.expect(flush["left_ms"] == 0, f"{flush['left_ms']} ms still queued")
                # Silent from here on, until the agent has something new to say.
                since = page.events.index(flush)
                line = await page.wait("line", since=since, where=lambda e: e["who"] == "agent")
                again = await page.wait("playing", since=since, where=lambda e: e["on"])
                run.expect(line is not None and again is not None, "no reply followed")
                if line is not None and again is not None:
                    run.expect(line["at_ms"] <= again["at_ms"], "the old audio went on")
            await page.press("stop")
            run.expect(_released(await page.look()), "the page did not let go")
            _add_lines(run, CallResult(), page.events, 0.0)
        return run

    async def hang_up_and_call_again(self, index: int) -> PageRun:
        run = PageRun("hang up, then call again at once", MIC_RATES[index % 2])
        async with self.page(run.rate) as page:
            await page.press("start")
            await page.wait("playing", where=lambda event: event["on"])
            await asyncio.sleep(0.8)
            await page.press("stop")
            after = await page.look()
            run.expect(_released(after), f"the page did not let go: {after}")
            run.expect(page.status() == "Call ended.", f"the page says {page.status()!r}")
            # Before the server has answered the first goodbye.
            since = len(page.events)
            await page.press("start")
            greeted = await page.wait("playing", since=since, where=lambda event: event["on"])
            run.expect(greeted is not None, "the second call was never answered")
            await asyncio.sleep(1.5)
            during = await page.look()
            run.expect(during.get("contexts_open") == 1, f"the second call died: {during}")
            run.expect(page.status().startswith("Connected"), f"the page says {page.status()!r}")
            run.expect(
                await page.wait("close", limit_s=0.1) is not None, "the first call never closed"
            )
            await page.press("stop")
            run.expect(_released(await page.look()), "the second call did not let go")
        return run

    async def wrong_token(self) -> PageRun:
        run = PageRun("wrong access token", MIC_RATES[0])
        async with self.page(run.rate, token="not-the-token") as page:
            await page.press("start")
            closed = await page.wait("close")
            run.close_code = closed["code"] if closed else None
            run.expect(run.close_code == 1008, f"closed with {run.close_code}")
            run.expect("Access denied" in page.status(), f"the page says {page.status()!r}")
            run.expect(_released(await page.look()), "the page did not let go")
        return run

    async def server_stops(self, stop: Callable[[], Awaitable[None]]) -> PageRun:
        run = PageRun("the server stops during a call", MIC_RATES[0])
        async with self.page(run.rate) as page:
            await page.press("start")
            await page.wait("playing", where=lambda event: event["on"])
            await stop()
            closed = await page.wait("close", limit_s=30)
            run.close_code = closed["code"] if closed else None
            run.expect(closed is not None, "the page was never told")
            run.expect("Connection lost" in page.status(), f"the page says {page.status()!r}")
            run.expect(_released(await page.look()), "the page did not let go")
        return run

    async def sessions_closed(self) -> tuple[int, int]:
        """Calls the server opened and closed, once they match or five seconds have passed."""
        for _ in range(50):
            text = self.log.read_text(encoding="utf-8")
            counts = text.count("ws_session_open"), text.count("ws_session_close")
            if counts[0] == counts[1]:
                break
            await asyncio.sleep(0.1)
        return counts


def _released(look: dict[str, Any]) -> bool:
    """Microphone off, audio closed, and only the Call button left to press."""
    return bool(
        look.get("tracks_open") == 0
        and look["contexts_open"] == 0
        and look["sound_ms"] == 0
        and look["start"]
        and not look["stop"]
    )


def _add_lines(
    run: PageRun, result: CallResult, events: list[dict[str, Any]], started: float
) -> None:
    for event in events:
        if event["event"] == "line":
            who, text = event["who"], event["text"]
            run.transcript.append((who, text))
            result.turns.append(Turn(who, text, time.monotonic() - started))


def _responses(events: list[dict[str, Any]]) -> list[int]:
    """Milliseconds from the end of each caller turn to the first sound of the answer."""
    out: list[int] = []
    ended: int | None = None
    for event in events:
        if event["event"] == "speaking":
            ended = None if event["on"] else event["at_ms"]
        elif event["event"] == "playing" and event["on"] and ended is not None:
            out.append(event["at_ms"] - ended)
            ended = None
    return out


def _first_number(transcript: list[tuple[str, str]], phone: str) -> bool | None:
    """Whether the first full number a real person said was read back right."""
    said = False
    for who, text in transcript:
        if who == "person" and len(text.split()) == len(phone):
            said = True
        elif said and who == "agent":
            read_back = _READ_BACK.search(text)
            if read_back is not None:
                return read_back[0] == say_phone(phone)
            if _ASKED_AGAIN.search(text):
                return False
    return None


async def run_all(args: argparse.Namespace, folder: Path) -> list[PageRun]:
    people = People(args.people)
    if not people.names:
        raise SystemExit(f"no speaker in {args.people} has recorded all of: {', '.join(WORDS)}")
    db, log, port = folder / "clinic.sqlite", folder / "server.log", args.port or _free_port()
    server = running_server(db, log, port, slots=args.parallel)
    await asyncio.to_thread(server.__enter__)
    running = True

    async def stop() -> None:
        nonlocal running
        running = False
        await asyncio.to_thread(server.__exit__, None, None, None)

    try:
        bench = Bench(port, db, log, folder, people, PiperCaller(args.voice), Settings())
        gate = asyncio.Semaphore(args.parallel)

        async def one(work: Awaitable[PageRun]) -> PageRun:
            async with gate:
                return show(await work)

        first = args.first
        work: list[Awaitable[PageRun]] = [bench.wrong_token()]
        work += [bench.hang_up_and_call_again(index) for index in range(2)]
        work += [bench.talk_over(first + index, aec=True) for index in range(args.interruptions)]
        work += [bench.talk_over(first + args.interruptions, aec=False)]
        work += [
            bench.full_call("person", first + index, interrupt=index % 4 == 3)
            for index in range(args.callbacks)
        ]
        work += [
            bench.full_call(
                "book" if index % 2 else "book_in_one", first + args.callbacks + index // 2
            )
            for index in range(args.bookings)
        ]
        runs = list(await asyncio.gather(*(one(item) for item in work)))
        opened, closed = await bench.sessions_closed()
        tidy = PageRun("the server closed every call", 0, detail=f"{closed} of {opened}")
        tidy.expect(opened == closed, f"{opened} opened, {closed} closed")
        return [*runs, show(tidy), show(await bench.server_stops(stop))]
    finally:
        if running:
            await stop()


def show(run: PageRun) -> PageRun:
    mark = "FAIL" if run.problems or run.wrong_write else "miss" if run.success is False else "ok  "
    print(f"{mark} {run.scenario} ({run.rate} Hz) {run.person} {run.detail}", flush=True)
    if mark != "ok  ":
        lines = [*run.problems, *(f"{who:9} {text}" for who, text in run.transcript)]
        print(*(f"       {line}" for line in lines), sep="\n", flush=True)
    return run


def summarize(runs: list[PageRun]) -> dict[str, object]:
    numbers = [run.number_first_try for run in runs if run.number_first_try is not None]
    latency = sorted(value for run in runs for value in run.response_ms)
    talked = [run for run in runs if run.scenario == "talk over the greeting"]
    cuts = [item["speech_ms"] for run in talked for item in run.flushes if item["speech_ms"]]
    calls = [run for run in runs if run.success is not None]
    names = dict.fromkeys(run.scenario for run in runs)
    return {
        "page_worked": {
            name: f"{sum(r.scenario == name and not r.problems for r in runs)}"
            f"/{sum(r.scenario == name for r in runs)}"
            for name in names
        },
        "calls_as_asked": {
            str(rate): f"{sum(r.rate == rate and bool(r.success) for r in calls)}"
            f"/{sum(r.rate == rate for r in calls)}"
            for rate in MIC_RATES
        },
        "wrong_writes": sum(run.wrong_write for run in calls),
        "people": len({run.person for run in runs if run.person}),
        "real_turns": sum(run.real_turns for run in runs),
        "synthetic_turns": sum(run.synthetic_turns for run in runs),
        "real_number_right_first_time": f"{sum(numbers)}/{len(numbers)}",
        "response_ms_p50": round(statistics.median(latency)) if latency else None,
        "cut_ms_p50": round(statistics.median(cuts)) if cuts else None,
        "last_words_lost_ms_max": max((run.cut_ms or 0 for run in runs), default=0),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--people", type=Path, required=True, help="folder of Google Speech Commands v2"
    )
    parser.add_argument("--callbacks", type=int, default=8, help="calls that end in a callback")
    parser.add_argument("--bookings", type=int, default=4)
    parser.add_argument("--interruptions", type=int, default=4)
    parser.add_argument("--first", type=int, default=0, help="index of the first person")
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    load = [os.getloadavg()[0]]
    with tempfile.TemporaryDirectory(prefix="turnwise-page-") as folder:
        runs = asyncio.run(run_all(args, Path(folder)))
    load.append(os.getloadavg()[0])
    summary = summarize(runs)
    print(json.dumps(summary, indent=2))
    if args.out is not None:
        report = {
            "date": datetime.now().date().isoformat(),
            "host": f"{platform.machine()}, {os.cpu_count()} CPUs, no GPU",
            # Above the CPU count, the times below measure the other programs too.
            "load_before_and_after": [round(value, 1) for value in load],
            "microphone": "recordings; no browser, no device, no echo",
            "summary": summary,
            "runs": [asdict(run) for run in runs],
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    # A call the recognizer lost is counted, not failed: that is evals.spoken's subject.
    return int(any(run.problems or run.wrong_write for run in runs))


if __name__ == "__main__":
    raise SystemExit(main())
