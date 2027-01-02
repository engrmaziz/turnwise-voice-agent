# ADR-014: Judge the agent by phoning it

- Status: Accepted
- Date: 2026-12-28

## Context

The scripted evaluation injected slots and passed, while a real call could not be
finished. The browser could not play the audio, a pause ended listening, and "next
Tuesday at three" never became a date. No test spoke, so no test failed.

## Decision

`evals/spoken` is the measure of whether the agent works. It starts the real server,
connects to the real socket, and holds a call with a synthetic voice. The caller answers
the question it hears, corrects a wrong readback, and sometimes interrupts. The database
decides whether the call did what the caller wanted. What the agent said does not count.

A wrong write is counted apart from a failure: a visit the caller did not ask for, or a
callback promised to a number that is not theirs. A failed call costs a minute. A wrong
write costs somebody an appointment.

CI phones the server on every pull request and fails on any wrong write.

## Consequences

- Calls run in real time, so CI holds eight and the published numbers take about an hour.
- The caller's voice is a model too, so its result is an upper bound for real callers.
  Recordings of real people and a simulated phone line are measured apart and do worse.
  Crosstalk and people who change their mind are still missing.
- The scripted scenarios stay. They are fast and cover states that speech reaches rarely.
- The recognizer's real mistakes, found this way, are test cases in `tests/test_grounding.py`
  and `tests/test_phone_number.py`.
