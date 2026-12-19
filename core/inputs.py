"""Picking the right input file when a folder holds several - one rule each, shared, so no step guesses on its own.

Background: steps used to take "the alphabetically last CSV" (which was `user_reports.csv`, not the fire labels) or a
hard-coded `fire_labels.csv` that does not exist (the export is dated, e.g. `fire_labels_20260808.csv`), and one step read
a static bundle from outside the data folder. Each of those failed quietly.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

_DATED = re.compile(r"(\d{8})")
_VERSIONED = re.compile(r"_(\d{4})\.(\d+)\.nc$")


def newest_fire_labels_csv(folder: Path) -> Optional[Path]:
    """The newest fire-labels export: `fire_labels_YYYYMMDD.csv` by the date in its name, else `fire_labels.csv`.
    Other CSVs in the folder (user_reports.csv, detections.csv, ...) are never picked."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    dated = [(m.group(1), p) for p in folder.glob("fire_labels_*.csv") if (m := _DATED.search(p.name))]
    if dated:
        return max(dated)[1]
    plain = folder / "fire_labels.csv"
    return plain if plain.is_file() else None


def newest_static_bundle(folder: Path, family: str = "fire_behavior_static") -> Optional[Path]:
    """The newest `<family>_YYYY.N.nc` bundle in the data folder's static/bundles (by version, not file date)."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    versioned = [((int(m.group(1)), int(m.group(2))), p) for p in folder.glob(f"{family}_*.nc") if (m := _VERSIONED.search(p.name))]
    return max(versioned)[1] if versioned else None
