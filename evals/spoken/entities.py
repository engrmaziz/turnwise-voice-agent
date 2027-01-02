"""Do the values survive the recognizer? Many voices, real decoding, exact comparison.

    uv run python -m evals.spoken.entities --speakers 40

Each voice says one phrase per slot. The audio goes through the same recognizer
settings, hotword lists, and parsers as a call. A value counts only if it is
exactly right. Faster than real time, so it can cover many speakers.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import structlog

from evals.spoken.call import FRAME, RATE, PiperCaller
from evals.spoken.caller import Plan, make_plan, phone_words
from evals.spoken.channel import CHANNELS, LINE_RATE, MOMENTS, Channel, channel_named, to_line
from evals.spoken.run import SPEAKERS, VOICE
from models.asr_zipformer import ZipformerRecognizer, ZipformerUtterance, load_zipformer_recognizer
from models.number_reader import ReadFn, load_reader
from nlp.grounding import ground
from nlp.hotwords import hotwords_for, load_heard_as, load_roster
from nlp.intent_rules import rule_intent
from nlp.urgent import keyword_list, urgency
from nlp.yes_no import read_answer
from pipeline.audio.format import PhoneUpsampler
from pipeline.stages.asr import settle_number
from server.config import Settings
from tools.calendar import same_name


@dataclass(frozen=True, slots=True)
class Phrase:
    kind: str
    text: str
    # Hotword list and expected slot, as the dialogue sets them for the question.
    slot: str
    want: str


def phrases(plan: Plan) -> list[Phrase]:
    day = plan.day_words.removeprefix("on ")
    return [
        Phrase("phone", f"{phone_words(plan.phone)}.", "phone", plan.phone),
        Phrase("name", f"My name is {plan.name}.", "patient_name", plan.name),
        Phrase("doctor", f"{plan.doctor.replace('Dr.', 'Doctor')}, please.", "doctor", plan.doctor),
        Phrase("date", f"{day.capitalize()}.", "date", plan.day.isoformat()),
        Phrase("time", f"At {plan.time_words}.", "time", plan.time),
        Phrase("yes", "Yes, please.", "confirm", "yes"),
        Phrase("no", "No, that's wrong.", "confirm", "no"),
        Phrase("book", "I'd like to book an appointment.", "greet", "book"),
        Phrase("cancel", "I want to cancel my appointment.", "greet", "cancel"),
        Phrase("reschedule", "I need to move my appointment.", "greet", "reschedule"),
        Phrase("urgent", "I have chest pain and I can't breathe.", "greet", "medical"),
    ]


def understood(phrase: Phrase, heard: str, settings: Settings, roster: tuple[str, ...]) -> str:
    """What the call would store or do after these words."""
    if phrase.kind in {"yes", "no"}:
        return read_answer(heard)
    if phrase.kind == "urgent":
        return urgency(heard, settings)
    if phrase.slot == "greet":
        return rule_intent(heard)
    zone = ZoneInfo(settings.clinic_timezone)
    values = ground(
        heard,
        tagged={},
        expected_slot=phrase.slot,
        now=datetime.now(zone),
        zone=zone,
        roster=roster,
        settings=settings,
        heard_as=load_heard_as(Path(settings.doctor_roster_path)),
    ).values
    value = values.get(phrase.slot, "")
    if phrase.slot == "patient_name" and value and same_name(value, phrase.want):
        return phrase.want
    return value


def with_room(pcm: bytes, snr_db: float | None, seed: int) -> bytes:
    """Half a second of room before, as the pre-roll gives, and a pause after."""
    rng = np.random.default_rng(seed)
    speech = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    level = 12.0
    if snr_db is not None:
        level = math.sqrt(float(np.mean(speech**2))) / 10 ** (snr_db / 20.0)
    padded = np.concatenate([np.zeros(RATE // 2), speech, np.zeros(RATE * 4 // 5)])
    noisy = padded + rng.normal(0.0, level, padded.size)
    return np.clip(noisy, -32768, 32767).astype("<i2").tobytes()


def received(pcm: bytes, channel: Channel | None, rate: int, seed: int) -> bytes:
    """What the recognizer gets once the sound has crossed the channel and the socket."""
    if channel is not None:
        pcm = channel(pcm, seed)
    if rate == RATE:
        return pcm
    return PhoneUpsampler().push(to_line(pcm))


def recognizer_from(settings: Settings) -> ZipformerRecognizer:
    return load_zipformer_recognizer(
        encoder=Path(settings.asr_zipformer_encoder_path),
        decoder=Path(settings.asr_zipformer_decoder_path),
        joiner=Path(settings.asr_zipformer_joiner_path),
        tokens=Path(settings.asr_zipformer_tokens_path),
        sample_rate=RATE,
        hotword_score=settings.hotword_score,
    )


def number_reader_from(settings: Settings) -> ReadFn | None:
    """The second listen for phone numbers, unless it is turned off."""
    if not settings.number_model_path:
        return None
    return load_reader(
        Path(settings.number_model_path),
        Path(settings.number_tokens_path),
        threads=settings.number_threads,
    )


def transcribe(recognizer: ZipformerRecognizer, pcm: bytes, hotwords: tuple[str, ...]) -> str:
    stream = ZipformerUtterance(
        recognizer=recognizer, generation=0, sample_rate=RATE, hotwords=hotwords
    )
    size = FRAME * 2
    # As in a call: the pre-roll and the first 200 ms of the voice arrive together.
    start = 35 * size
    stream.push(pcm[:start])
    for at in range(start, len(pcm), size):
        stream.push(pcm[at : at + size].ljust(size, b"\x00"))
    return stream.finish().text


def measure(
    speakers: int,
    snr_db: float | None,
    settings: Settings,
    voice: Path,
    *,
    first: int = 0,
    channel: Channel | None = None,
    rate: int = RATE,
) -> dict[str, object]:
    zone = ZoneInfo(settings.clinic_timezone)
    roster = load_roster(Path(settings.doctor_roster_path))
    recognizer = recognizer_from(settings)
    reader = number_reader_from(settings)
    mouth = PiperCaller(voice)
    right: Counter[str] = Counter()
    total: Counter[str] = Counter()
    misses: list[dict[str, str]] = []
    for index in range(first, first + speakers):
        plan = make_plan("book", index, datetime.now(zone).date(), roster)
        speaker = (index * 37 + 11) % SPEAKERS
        for row, phrase in enumerate(phrases(plan)):
            hot = hotwords_for(
                phrase.slot,
                clinic_name=settings.clinic_name,
                doctors=roster,
                always=keyword_list(settings),
            )
            pcm = with_room(mouth.speak(phrase.text, speaker), snr_db, index)
            pcm = received(pcm, channel, rate, index * MOMENTS + row)
            heard = transcribe(recognizer, pcm, tuple(hot))
            if reader is not None and phrase.slot == "phone":
                heard = settle_number(heard, reader(pcm), settings)
            got = understood(phrase, heard, settings, roster)
            total[phrase.kind] += 1
            if got == phrase.want:
                right[phrase.kind] += 1
            else:
                misses.append({"said": phrase.text, "heard": heard, "got": got})
    return {
        "speakers": speakers,
        "snr_db": snr_db,
        "hotword_score": settings.hotword_score,
        "exact": {kind: f"{right[kind]}/{total[kind]}" for kind in total},
        "rate": {kind: round(right[kind] / total[kind], 3) for kind in total},
        "misses": misses,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speakers", type=int, default=40)
    parser.add_argument("--first", type=int, default=0, help="index of the first speaker")
    parser.add_argument("--snr-db", type=float, action="append", default=None)
    parser.add_argument("--channel", choices=CHANNELS, help="simulated line or microphone")
    parser.add_argument("--rate", type=int, choices=(RATE, LINE_RATE), default=RATE)
    parser.add_argument("--noise-dir", type=Path, help="recorded noise for --channel room")
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    # One debug line per phrase would bury the result.
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    settings = Settings()
    levels: list[float | None] = [None, *(args.snr_db or [])]
    reports = [
        measure(
            args.speakers,
            level,
            settings,
            args.voice,
            first=args.first,
            channel=channel_named(args.channel, args.noise_dir) if args.channel else None,
            rate=args.rate,
        )
        | {"channel": args.channel, "sample_rate": args.rate}
        for level in levels
    ]
    for report in reports:
        print(json.dumps({"snr_db": report["snr_db"], "exact": report["exact"]}))
    if args.out is not None:
        args.out.write_text(json.dumps(reports, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
