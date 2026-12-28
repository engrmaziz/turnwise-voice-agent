# Results

| File | What it is |
|---|---|
| [spoken_calls.md](spoken_calls.md) | **Current.** Spoken calls with the real server, judged by the database |
| `spoken_*.json` | The same runs, with the transcript of every call |
| `phase1.md` to `phase10_*.md` | History. Measured while each phase was built, on another machine, with parts of the system stubbed. The commands in them may no longer exist |
| `bench/` | Single models timed on their own |

Regenerate the current ones with `make spoken`, `make entities`, and `make urgent`. `uv run python -m evals.spoken.report`
writes the summary from the saved runs.
