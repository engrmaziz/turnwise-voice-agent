# ADR-017: Listen twice to a phone number

- Status: Accepted
- Date: 2027-01-02

## Context

Recordings of real people showed where the agent fails: only about half of the ten-digit numbers
they said were understood the first time. The streaming recognizer learned English from
audiobooks. A lone "four" came back as "call" or "paul", and every new spelling helped the
speakers it was written for far more than anyone else.

Ten open models heard the same 100 people say a number
([number_models.json](../results/number_models.json)):

| Model | Right of 100 | Size | Seconds of work for each second of speech |
|---|---|---|---|
| Streaming Zipformer, in use | 73 | 73 MB | 0.088 |
| Zipformer, GigaSpeech | 81 | 70 MB | 0.023 |
| Parakeet TDT-CTC 110M, free text | 86 | 126 MB | 0.038 |
| Whisper base.en | 87 | 151 MB | 0.107 |
| FastConformer streaming CTC | 88 | 125 MB | 0.122 |
| Parakeet TDT 0.6B v2 | 90 | 629 MB | 0.155 |
| Whisper small.en | 96 | 357 MB | 0.268 |
| **Parakeet 110M, digits only** | **94** | 126 MB | 0.038 |

Moonshine base got 5 and two other streaming models 41 and 30. Nemotron was left out because it
was trained on the recordings used here.

## Decision

While a phone number is expected, or when one turns up elsewhere, Parakeet TDT-CTC 110M listens
to the same sound as the first recognizer. It is not asked for a sentence. Its scores are
searched for the best path through a grammar of digits and the words around them
(`models/number_reader.py`). What it wrote freely as "F, nine, three" becomes 5 9 3, because "F"
is not in the grammar.

If the best path is much worse than the model's free choice, it was no number, and the first
recognizer's words stand. They also stand in an emergency, and when the second listen is late.

## Consequences

- On 200 people no test of numbers had used, 181 were understood the first time instead of 128
  ([results](../results/people_and_lines.md)).
- One more model: 126 MB in the image, about 200 MB more memory (706 MB against 508 MB for the
  server), and CC BY 4.0, which asks for credit.
- A phone number takes more work, in parallel with the first recognizer. Nothing else does. With six
  calls at once, the same 24 callers waited 529 ms at the median instead of 509.
- The first recognizer still leads the conversation, because it streams and can be pulled toward
  names. A single model for both would be simpler and is worth a try.
- `TURNWISE_NUMBER_MODEL_PATH=` turns it off.
