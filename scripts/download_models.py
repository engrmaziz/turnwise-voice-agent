"""Download locked model files and refuse a sha256 mismatch."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tomllib
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

LOCK_PATH = Path("models/lock.toml")
DEFAULT_GROUPS = ("core",)


class LockError(ValueError):
    """Lock file, download, or hash check failed."""


def load_lock(path: Path) -> dict[str, object]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise LockError("lock must be a mapping")
    return raw


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def verify_file(path: Path, expected: str) -> None:
    digest = sha256_bytes(path.read_bytes())
    if digest != expected:
        raise LockError(f"hash mismatch for {path}: got {digest} expected {expected}")


def extract_member(payload: bytes, member: str) -> bytes:
    """Read one named file out of a zip or wheel. Nothing else is written to disk."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            return archive.read(member)
    except (KeyError, zipfile.BadZipFile) as exc:
        raise LockError(f"archive has no readable member {member}") from exc


def download_one(row: dict[str, object], *, required: bool, check_only: bool = False) -> str:
    name = str(row.get("name") or "")
    path = str(row.get("path") or "")
    expected = str(row.get("sha256") or "").strip()
    url = str(row.get("url") or "").strip()
    if not name or not path:
        raise LockError("model row needs name and path")
    dest = Path(path)
    if not expected:
        if required:
            raise LockError(f"{name} has empty sha256 and --required is set")
        return f"skipped:{name}:empty_sha256"
    if dest.is_file():
        verify_file(dest, expected)
        _export_bpe_vocab(row, dest)
        return f"ok:{name}:existing"
    if check_only:
        raise LockError(f"{name} is missing at {dest}")
    if not url:
        raise LockError(f"{name} missing url")
    payload = _fetch(name, url, timeout_s=_timeout_s(row))
    member = str(row.get("member") or "").strip()
    if member:
        payload = extract_member(payload, member)
    digest = sha256_bytes(payload)
    if digest != expected:
        raise LockError(f"hash mismatch for {name}: got {digest} expected {expected}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Rename last so an interrupted run cannot leave half a model at the final path.
    partial = dest.with_name(dest.name + ".part")
    partial.write_bytes(payload)
    partial.replace(dest)
    _export_bpe_vocab(row, dest)
    return f"ok:{name}:downloaded"


def _fetch(name: str, url: str, *, timeout_s: int) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "turnwise-download/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise LockError(f"download failed for {name}: {exc}") from exc
    if not isinstance(payload, bytes):
        raise LockError(f"download for {name} was not bytes")
    return payload


def _export_bpe_vocab(row: dict[str, object], dest: Path) -> None:
    if str(row.get("name") or "") != "zipformer_en_2023_06_26_bpe_model":
        return
    try:
        from models.asr_zipformer import export_bpe_vocab_from_model
    except ImportError:
        return
    try:
        export_bpe_vocab_from_model(dest, dest.with_name("bpe.vocab"))
    except ImportError:
        return


def _timeout_s(row: dict[str, object]) -> int:
    raw = row.get("timeout_s", 60)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return 60
    timeout = int(raw)
    return timeout if timeout > 0 else 60


def run(
    lock_path: Path,
    *,
    required: bool,
    groups: tuple[str, ...] | None = None,
    check_only: bool = False,
) -> list[str]:
    payload = load_lock(lock_path)
    lock_required = bool(payload.get("required", False))
    require = required or lock_required
    models = payload.get("model")
    if not isinstance(models, list):
        raise LockError("lock needs [[model]] rows")
    results: list[str] = []
    for row in models:
        if not isinstance(row, dict):
            raise LockError("model row must be a mapping")
        if groups is not None and str(row.get("group") or "core") not in groups:
            continue
        results.append(download_one(row, required=require, check_only=check_only))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=LOCK_PATH)
    parser.add_argument("--required", action="store_true")
    parser.add_argument(
        "--group",
        action="append",
        help="lock group to fetch; repeatable. Default is core. Use all for every row.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the files on disk and download nothing",
    )
    args = parser.parse_args(argv)
    chosen = tuple(args.group) if args.group else DEFAULT_GROUPS
    try:
        rows = run(
            args.lock,
            required=args.required,
            groups=None if "all" in chosen else chosen,
            check_only=args.check,
        )
    except LockError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    for row in rows:
        sys.stdout.write(row + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
