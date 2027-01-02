# Run and operate Turnwise

## On your machine

Python 3.11 and [uv](https://docs.astral.sh/uv/). About 300 MB of libraries and 130 MB of
models are downloaded once, and each model is checked against a hash in `models/lock.toml`.

```bash
make setup   # libraries, models, and a .env with fresh secrets
make run     # http://localhost:8000
```

Open the page, enter the `TURNWISE_ACCESS_TOKEN` from `.env`, and press **Call**.
Headphones work best. Without `make`, run the lines in the `Makefile` yourself.

## In a container

```bash
python3 scripts/make_env.py
docker compose up --build                       # http://localhost:8010
docker compose --profile monitoring up --build  # plus Prometheus, Grafana, Jaeger
```

The image holds the models, runs as an ordinary user, and can write only to its `/data`
volume. Ports are published on this machine only. The Grafana dashboard is at
`http://localhost:3000`, and `docker compose exec app python -m tools.handoff` lists the
people waiting for a call back.

## For other people

Browsers allow the microphone only over HTTPS or on localhost, so put a proxy with a
certificate in front. It has to pass WebSockets. With [Caddy](https://caddyserver.com):

```
clinic.example.com {
    reverse_proxy 127.0.0.1:8010
}
```

If the page is served from another address than the socket, list that address in
`TURNWISE_ALLOWED_ORIGINS`. The access token is one shared secret. It keeps strangers out,
and it does not say who is calling.

## Fit it to a clinic

- `data/doctors.txt`: one doctor a line. When a transcript shows a name coming out wrong,
  add what the recognizer wrote: `Dr. Lila Nguyen = lewin, lenuian`.
- `data/faq.md`: a heading, a `Keywords:` line, and the sentence to say.
- `.env`: clinic name, time zone, closed dates, and a webhook for callback requests.
- Everything else: [CONFIGURATION.md](CONFIGURATION.md).

In the container, mount your own files over `/app/data/doctors.txt` and `/app/data/faq.md`.

## Look after it

| | |
|---|---|
| Is it up | `/health` is 200 while the process lives. `/ready` is 200 when it can take a call, and otherwise names what is missing |
| Who is waiting | `python -m tools.handoff`, or set `TURNWISE_HANDOFF_WEBHOOK_URL` |
| Back up | `sqlite3 turnwise.sqlite ".backup copy.sqlite"`, also while it runs |
| Keep less | `TURNWISE_DATA_RETENTION_DAYS`, 90 by default |
| Change a secret | Edit `.env` and restart. A new `TURNWISE_PII_HASH_KEY` makes old log hashes unmatchable |
| How many calls | `TURNWISE_WS_MAX_SESSIONS`, 8 by default. See what one machine carries in [spoken_calls.md](results/spoken_calls.md) |

Worth an alert: `turnwise_calendar_errors_total`, `turnwise_handoff_webhook_errors_total`,
and `turnwise_backpressure_timeouts_total` going up at all, and the 95th percentile of
`turnwise_ttfa_seconds` above 1.5 seconds.

One process owns the database file. To take more calls than one machine can carry, the
calendar has to move to a shared database first.

## Check it

```bash
make check     # format, lint, strict types
make test      # Python and browser client
make spoken    # phones the real server and judges the calls by the database
make entities  # how often names, dates, times, and numbers survive recognition
make urgent    # how many spoken emergencies are recognized
make page PEOPLE=folder  # calls through the page's own code; folder is Google Speech Commands v2 (needs Node 22)
```

Over a simulated line: `uv run python -m evals.spoken.run --channel phone --rate 8000` (or
`phone_bad`, `room`, `handset_clip`). With real people saying the digits, yes, and no: add
`--recorded folder`, where folder is [Speech Commands v2](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
unpacked (2.4 GB). `python -m evals.spoken.recorded --help` lists the other recordings.
