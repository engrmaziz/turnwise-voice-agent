# Results

| File | What it is |
|---|---|
| [spoken_calls.md](spoken_calls.md) | **Current.** Spoken calls with the real server, judged by the database |
| [people_and_lines.md](people_and_lines.md) | **Current.** Recordings of real people, a simulated phone line and room, and the page's microphone code |
| `people_*.json`, `line_*.json`, `singles_*.json`, `page_calls.json` | The runs behind it |
| `number_models.json` | Ten open speech models on the same 100 spoken phone numbers |
| `spoken_*.json` | The same runs, with the transcript of every call |
| `phase1.md` to `phase10_*.md` | History. Measured while each phase was built, on another machine, with parts of the system stubbed. The commands in them may no longer exist |
| `bench/` | Single models timed on their own |

Regenerate the current ones with `make spoken`, `make entities`, and `make urgent`. `uv run python -m evals.spoken.report`
writes the first summary from the saved runs, and `evals.spoken.report_people` the second.
