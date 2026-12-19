import hashlib
import io
import zipfile
from unittest.mock import Mock

import pytest

from smf import transfer
from smf.transfer import download_part


def test_transfer_resumes_and_repeat_sync_skips_verified_zip(tmp_path):
    content = b"example archive content"
    sha = hashlib.sha256(content).hexdigest()
    part = {"key": "day-archive/2026-10-01/hrrr.zip", "size": len(content), "sha256": sha}
    target = tmp_path / "hrrr.zip"
    partial = target.with_suffix(f".{sha}.part")
    partial.write_bytes(content[:8])
    storage = Mock()
    storage.get_object.return_value = {
        "ContentRange": f"bytes 8-{len(content) - 1}/{len(content)}", "Body": io.BytesIO(content[8:]),
    }
    download_part(storage, "test-bucket", part, target)
    assert target.read_bytes() == content
    assert not partial.exists()
    storage.get_object.assert_called_once_with(Bucket="test-bucket", Key=part["key"], Range="bytes=8-")
    download_part(storage, "test-bucket", part, target)
    assert storage.get_object.call_count == 1


def test_transfer_rejects_corrupt_zip_before_installing(tmp_path):
    target = tmp_path / "hrrr.zip"
    storage = Mock()
    storage.get_object.return_value = {"Body": io.BytesIO(b"bad")}
    with pytest.raises(RuntimeError, match="checksum"):
        download_part(storage, "test-bucket", {"key": "hrrr.zip", "size": 3, "sha256": "0" * 64}, target)
    assert not target.exists()
    assert not list(tmp_path.iterdir())


def test_r2_transfer_restores_a_selected_day_into_training_cache(monkeypatch, tmp_path):
    day = "2026-10-01"
    member = "archive/raw_data/raw_data_20261001.json"
    content = b'{"example": true}'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(member, content)
    payload = buffer.getvalue()
    part = {
        "status": "present", "key": f"day-archive/{day}/observations.zip",
        "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        "members": [{"name": member, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}],
    }
    storage = Mock()
    storage.get_object.return_value = {"Body": io.BytesIO(payload)}
    monkeypatch.setattr(transfer, "r2_client", lambda: storage)
    monkeypatch.setenv("SMF_DAY_ARCHIVE_PREFIX", "day-archive")
    monkeypatch.setattr(transfer, "read_manifest", lambda *_: {
        "day": day, "complete": True, "components": {"observations": part},
    })
    monkeypatch.setattr(transfer.paths, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(transfer.day_restore, "DAY_ARCHIVE_DIR", tmp_path / "mirror")
    monkeypatch.setattr(transfer.day_restore, "MANIFEST_PATH", tmp_path / "restore.json")
    assert transfer.pull_r2([day], ["observations"]) == 0
    assert (tmp_path / member).read_bytes() == content
    assert transfer.pull_r2([day], ["observations"]) == 0
    assert storage.get_object.call_count == 1
    (tmp_path / member).write_bytes(b"x" * len(content))
    assert transfer.pull_r2([day], ["observations"]) == 1
    assert (tmp_path / member).read_bytes() == b"x" * len(content)
