"""The files a new user meets first: .env, its example, the settings page, the image."""

from __future__ import annotations

import stat
from pathlib import Path

import yaml

from scripts.config_doc import SOURCE, TARGET, render
from scripts.make_env import write_env
from server.config import Settings

EXAMPLE = Path(".env.example")


def _values(text: str) -> dict[str, str]:
    lines = [line for line in text.splitlines() if line.startswith("TURNWISE_")]
    return dict(line.split("=", 1) for line in lines)


def test_the_example_names_only_real_settings() -> None:
    known = {f"TURNWISE_{name.upper()}" for name in Settings.model_fields}
    assert set(_values(EXAMPLE.read_text(encoding="utf-8"))) <= known


def test_make_env_fills_the_secrets_once(tmp_path: Path) -> None:
    target = tmp_path / ".env"
    assert write_env(EXAMPLE, target)
    written = _values(target.read_text(encoding="utf-8"))
    secrets = [written[name] for name in written if name.endswith(("_TOKEN", "_KEY"))]
    assert len(set(secrets)) == 3
    assert all(len(value) >= 32 for value in secrets)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    before = target.read_bytes()
    assert not write_env(EXAMPLE, target)
    assert target.read_bytes() == before


def test_the_settings_page_matches_the_code() -> None:
    """``python -m scripts.config_doc`` rewrites it after a change to Settings."""
    assert TARGET.read_text(encoding="utf-8") == render(SOURCE.read_text(encoding="utf-8"))


def test_compose_publishes_on_this_machine_only_and_needs_secrets() -> None:
    compose = yaml.safe_load(Path("compose.yaml").read_text(encoding="utf-8"))
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:"), name
    environment = compose["services"]["app"]["environment"]
    for secret in ("TURNWISE_ACCESS_TOKEN", "TURNWISE_METRICS_TOKEN", "TURNWISE_PII_HASH_KEY"):
        assert ":?" in environment[secret]
    known = {f"TURNWISE_{name.upper()}" for name in Settings.model_fields}
    assert set(environment) <= known


def test_the_image_holds_what_the_server_reads() -> None:
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    ignored = Path(".dockerignore").read_text(encoding="utf-8").splitlines()
    for folder in ("server", "pipeline", "dialogue", "nlp", "tools", "client"):
        assert f"COPY {folder} ./{folder}" in dockerfile
        assert f"!{folder}" in ignored
    assert "USER turnwise" in dockerfile
