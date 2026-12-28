"""The downloader accepts only the locked bytes and never leaves a partial file."""

import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from scripts import download_models
from scripts.download_models import LockError, download_one, run, verify_file


def _wheel(member: str, payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, payload)
    return buffer.getvalue()


def _row(tmp_path: Path, payload: bytes, **extra: object) -> dict[str, object]:
    return {
        "name": "fake",
        "path": str(tmp_path / "weights" / "fake.onnx"),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "url": "https://example.invalid/fake",
        **extra,
    }


def test_fake_file_hash_mismatch(tmp_path: Path) -> None:
    blob = tmp_path / "model.bin"
    blob.write_bytes(b"not-a-weight")
    with pytest.raises(LockError, match="hash mismatch"):
        verify_file(blob, "0" * 64)


def test_archive_member_is_extracted_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = b"onnx-bytes"
    monkeypatch.setattr(
        download_models, "_fetch", lambda *_a, **_k: _wheel("pkg/data/fake.onnx", body)
    )
    row = _row(tmp_path, body, member="pkg/data/fake.onnx")
    assert download_one(row, required=True) == "ok:fake:downloaded"
    dest = Path(str(row["path"]))
    assert dest.read_bytes() == body
    assert list(dest.parent.iterdir()) == [dest]


def test_wrong_download_leaves_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download_models, "_fetch", lambda *_a, **_k: b"tampered")
    row = _row(tmp_path, b"expected")
    with pytest.raises(LockError, match="hash mismatch"):
        download_one(row, required=True)
    assert not Path(str(row["path"])).exists()


def test_missing_member_is_a_lock_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download_models, "_fetch", lambda *_a, **_k: _wheel("other", b"x"))
    with pytest.raises(LockError, match="no readable member"):
        download_one(_row(tmp_path, b"x", member="wanted"), required=True)


def test_check_only_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(LockError, match="is missing"):
        download_one(_row(tmp_path, b"x"), required=True, check_only=True)


def test_group_filter_skips_other_rows(tmp_path: Path) -> None:
    lock = tmp_path / "lock.toml"
    lock.write_text(
        '[[model]]\nname = "a"\ngroup = "core"\npath = "a.bin"\nsha256 = ""\n'
        '[[model]]\nname = "b"\ngroup = "whisper"\npath = "b.bin"\nsha256 = ""\n',
        encoding="utf-8",
    )
    assert run(lock, required=False, groups=("core",)) == ["skipped:a:empty_sha256"]
    assert len(run(lock, required=False)) == 2
