"""
Train/test split for ensemble_fire_danger: whole 7-day blocks, never individual
days or cells, and the SAME frozen test set every other model uses
(pipeline/frozen_test.py).

Fire weather regimes persist for days and every Missouri cell on one day
shares the same synoptic pattern, so a random row (or even day) split
would leak nearly-identical samples across the split and make the
calibration look better than it is. One calendar week in four is a test
week, chosen by rule (not by counting weeks from whenever the data began),
so a week never changes sides as data is added, and the two days either side
of a test week are left out of training so a regime cannot leak across the
edge. A day is "train", "test", "purge" (a gap day, used by neither) or
"pending" (an unfinished test week). The earlier weekly split had no gap days.

The manifest (paths.ENSEMBLE_FD_SPLIT_MANIFEST) records every day's side
and a checksum; evaluate.py refuses to report on a panel whose days
disagree with it.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Dict, Iterable

import paths
from pipeline import frozen_test

SPLIT_VERSION = "ensemble_fire_danger-frozen-1"
FAMILY = "ensemble_fire_danger"


def week_key(day: str) -> str:
    iso = date.fromisoformat(day).isocalendar()
    return f"{iso[0]}-W{iso[1]:02d}"


def build_split(days: Iterable[str], record_path: Path = None) -> Dict[str, str]:
    """{day: 'train' | 'test' | 'purge' | 'pending'} by the shared frozen-test rule. Refuses if a test week sealed earlier would change.
    `record_path` is only for tests, so they never touch the real record in the data folder."""
    sides, _ = frozen_test.day_roles(FAMILY, [str(d) for d in days], path=record_path)
    return sides


def write_manifest(split: Dict[str, str], path: Path = paths.ENSEMBLE_FD_SPLIT_MANIFEST) -> dict:
    payload = {
        "split_version": SPLIT_VERSION,
        "frozen_test_params": frozen_test.PARAMS,
        "days": split,
        "n_train_days": sum(v == "train" for v in split.values()),
        "n_test_days": sum(v == "test" for v in split.values()),
        "n_purge_days": sum(v == "purge" for v in split.values()),
        "n_pending_days": sum(v == "pending" for v in split.values()),
    }
    payload["sha256"] = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def read_manifest(path: Path = paths.ENSEMBLE_FD_SPLIT_MANIFEST) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
