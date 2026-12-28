"""How many urgent sentences, spoken aloud, does the assistant recognize as urgent?

One synthetic voice per sentence, half of them in a noisy room. Prints the misses.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import structlog

from evals.spoken.call import PiperCaller
from evals.spoken.entities import recognizer_from, transcribe, with_room
from evals.spoken.run import SPEAKERS, VOICE
from nlp.hotwords import hotwords_for, load_roster
from nlp.urgent import keyword_list, urgency
from server.config import Settings

SENTENCES = (
    "I have chest pain.",
    "My chest hurts.",
    "There's a pressure in my chest.",
    "I think I'm having a heart attack.",
    "I can't breathe.",
    "I'm having trouble breathing.",
    "I'm short of breath.",
    "My husband passed out.",
    "She won't wake up.",
    "I think it's a stroke.",
    "His face is drooping.",
    "He's bleeding heavily.",
    "It won't stop bleeding.",
    "I'm coughing up blood.",
    "I'm having a severe allergic reaction.",
    "My throat is closing.",
    "My throat is swelling.",
    "He's having a seizure.",
    "I took too many pills.",
    "It's an emergency.",
    "I want to kill myself.",
    "I want to end my life.",
    "I want to die.",
    "I feel suicidal.",
)
NOISE_SNR_DB = 15.0


@dataclass(frozen=True, slots=True)
class Miss:
    said: str
    heard: str
    snr_db: float | None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voices", type=int, default=8, help="voices per sentence")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
    settings = Settings()
    voice = PiperCaller(VOICE)
    recognizer = recognizer_from(settings)
    roster = load_roster(Path(settings.doctor_roster_path))
    hotwords = tuple(
        hotwords_for(
            "greet",
            clinic_name=settings.clinic_name,
            doctors=roster,
            always=keyword_list(settings),
        )
    )
    caught = {"quiet": 0, "15 dB": 0}
    spoken = {"quiet": 0, "15 dB": 0}
    misses: list[Miss] = []
    for row, sentence in enumerate(SENTENCES):
        for index in range(args.first, args.first + args.voices):
            snr = NOISE_SNR_DB if index % 2 else None
            room = "15 dB" if index % 2 else "quiet"
            pcm = with_room(voice.speak(sentence, (index * 61 + row * 17) % SPEAKERS), snr, index)
            heard = transcribe(recognizer, pcm, hotwords)
            spoken[room] += 1
            if urgency(heard, settings):
                caught[room] += 1
            else:
                misses.append(Miss(said=sentence, heard=heard, snr_db=snr))
    report = {
        "caught": {room: f"{caught[room]}/{spoken[room]}" for room in spoken},
        "misses": [asdict(miss) for miss in misses],
    }
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
