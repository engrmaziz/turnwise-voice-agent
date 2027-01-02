# Roadmap

What exists is in the [README](../README.md). The first ten phases and their measurements
are kept as they were written, in [plan/](plan/00_front_matter.md) and [results/](results/README.md).

## Before a real clinic

1. **One recognizer trained on conversation.** Phone numbers have a second model that is. Everything
   else still comes from one that learned from audiobooks, and recorded conversations come back with
   about half the words wrong. [Ten models compared on numbers](adr/ADR-017-listen-twice-to-numbers.md)
   are the place to start.
2. **Real callers.** A few dozen live calls with consent, from phones, with the accents the clinic
   hears. So far there are only [recordings](results/people_and_lines.md), and only of digits, yes,
   no, and people phoning a bank.
3. **A phone line.** A SIP or telephony bridge that speaks the same WebSocket. 8 kHz audio is
   measured over a simulated line, never over a real one.
4. **The clinic's calendar.** `tools/calendar.py` is the seam: offer, find, book, move, cancel.
   Its three rules (slot version, write key, one transaction) have to hold there too.
5. **Who is calling.** Name and number are enough for a demo. Reading out a real visit needs
   the clinic's own check, such as a date of birth on file.
6. **Privacy review.** Encryption at rest, an access log, agreements with whoever hosts it,
   and a lawyer. Nothing here is a compliance claim.
7. **A clinician's eye** on the emergency list and on every sentence it triggers.

## Next in the code

- A shared database, so more than one process can answer.
- Echo removal for a far microphone, which is where most calls fail today.
- Spelling a name letter by letter when it is misheard twice.
- Spanish, which needs its own recognizer, voice, parsers, and emergency list.
