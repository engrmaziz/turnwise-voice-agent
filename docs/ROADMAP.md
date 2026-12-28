# Roadmap

What exists is in the [README](../README.md). The first ten phases and their measurements
are kept as they were written, in [plan/](plan/00_front_matter.md) and [results/](results/README.md).

## Before a real clinic

1. **Real callers.** A few dozen recorded calls with consent, from phones, with the accents
   the clinic hears. Everything measured so far used a synthetic voice.
2. **A phone line.** A SIP or telephony bridge that speaks the same WebSocket. Phone audio is
   8 kHz, which the server accepts and nobody has measured.
3. **The clinic's calendar.** `tools/calendar.py` is the seam: offer, find, book, move, cancel.
   Its three rules (slot version, write key, one transaction) have to hold there too.
4. **Who is calling.** Name and number are enough for a demo. Reading out a real visit needs
   the clinic's own check, such as a date of birth on file.
5. **Privacy review.** Encryption at rest, an access log, agreements with whoever hosts it,
   and a lawyer. Nothing here is a compliance claim.
6. **A clinician's eye** on the emergency list and on every sentence it triggers.

## Next in the code

- A shared database, so more than one process can answer.
- A larger recognizer on a GPU, compared with the same spoken evaluation.
- Spelling a name letter by letter when it is misheard twice.
- Spanish, which needs its own recognizer, voice, parsers, and emergency list.
