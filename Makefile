.PHONY: setup run test check spoken entities urgent page

setup: ## Libraries, models, and a .env with fresh secrets
	uv sync --all-groups --extra tts --extra asr
	uv run python scripts/download_models.py
	uv run python scripts/make_env.py

run: ## The server, on http://localhost:8000
	uv run python -m server

test:
	uv run pytest
	cd client && npm test

check:
	uv run ruff format --check .
	uv run ruff check .
	uv run mypy --strict server pipeline models dialogue nlp tools evals training tests scripts

spoken: ## Phone the real server and judge the calls by the database
	uv run python scripts/download_models.py --group eval
	uv run python -m evals.spoken.run --calls 16

entities: ## How often each spoken value survives recognition
	uv run python scripts/download_models.py --group eval
	uv run python -m evals.spoken.entities --speakers 40

urgent: ## How many spoken emergencies are recognized
	uv run python scripts/download_models.py --group eval
	uv run python -m evals.spoken.urgent

page: ## make page PEOPLE=folder: calls through the page, real people saying yes, no, and digits
	uv run python scripts/download_models.py --group eval
	uv run python -m evals.page.run --people $(PEOPLE)
