"""What a model was built from, recorded with the model (so "which data, which code?" never needs detective work).

`collect()` is cheap (hashes one table, asks git for the commit) and never raises: a field that cannot be determined is
recorded as null with a reason, because a missing provenance record must not stop a training run - but it must be visible.
"""
from __future__ import annotations

import hashlib
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(*args: str, cwd: Path = REPO_ROOT) -> Optional[str]:
    try:
        result = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=20)
        return result.stdout.strip() if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def code_version(cwd: Path = REPO_ROOT) -> Dict[str, object]:
    commit = _git("rev-parse", "HEAD", cwd=cwd)
    dirty = _git("status", "--porcelain", "--untracked-files=no", cwd=cwd)
    return {"git_commit": commit, "git_dirty": bool(dirty) if dirty is not None else None,
            "note": None if commit else "not a git checkout, or git is unavailable"}


def file_fingerprint(path: Path) -> Dict[str, object]:
    path = Path(path)
    if not path.is_file():
        return {"path": str(path), "sha256": None, "bytes": None, "note": "file not found"}
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return {"path": path.name, "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def library_versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for name in ("xgboost", "pandas", "numpy", "scikit-learn", "xarray"):
        try:
            from importlib.metadata import version
            out[name] = version(name)
        except Exception:  # noqa: BLE001
            out[name] = "unknown"
    return out


def collect(*, training_table: Optional[Path] = None, rows: Optional[int] = None, first_time=None, last_time=None,
            days_used: Optional[int] = None, params: Optional[dict] = None, extra: Optional[dict] = None) -> Dict[str, object]:
    record: Dict[str, object] = {
        "schema": "smf-provenance-1",
        "recorded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code": code_version(),
        "libraries": library_versions(),
        "inputs": {
            "training_table": file_fingerprint(training_table) if training_table else None,
            "rows": rows, "days_used": days_used,
            "first_time": str(first_time) if first_time is not None else None,
            "last_time": str(last_time) if last_time is not None else None,
        },
        "params": params or {},
    }
    if extra:
        record.update(extra)
    return record
