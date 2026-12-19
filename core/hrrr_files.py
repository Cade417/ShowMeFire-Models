"""Which HRRR file stands for a day in the fuel-moisture pipeline.

The cache folder holds more than one kind of HRRR file for some days: the long-standing training file
`hrrr_YYYYMMDD_12z_f04-15.nc` (12z run, forecast hours 4-15 - what every historical day uses), plus, since the nightly
bundles are restored, the server's own `..._09z_f05-18.nc` (a different run and lead range) and a one-off
`..._reference.nc`. Snapshots are one per DATE, so the pipeline needs exactly one file per date, and it must be the
same kind every day - quietly mixing 09z f05-18 days into a 12z f04-15 history would corrupt the training data.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TRAINING_FILE = re.compile(r"^hrrr_(\d{4})(\d{2})(\d{2})_12z_f04-15\.nc$")


def snapshot_date(name: str) -> Optional[str]:
    """'YYYY-MM-DD' if `name` is a training-convention file, else None."""
    match = TRAINING_FILE.match(name)
    return f"{match[1]}-{match[2]}-{match[3]}" if match else None


def training_files(directory: Path) -> Tuple[Dict[str, Path], List[str]]:
    """({date: file}, [names ignored]) for one HRRR folder. Only training-convention files are used; anything else
    that looks like an HRRR file (other runs, other lead ranges, reference grids) is listed as ignored."""
    chosen: Dict[str, Path] = {}
    ignored: List[str] = []
    if not Path(directory).is_dir():
        return chosen, ignored
    for path in sorted(Path(directory).glob("hrrr_*.nc")):
        date = snapshot_date(path.name)
        if date:
            chosen[date] = path
        else:
            ignored.append(path.name)
    return chosen, ignored


def training_file_for(directory: Path, yyyymmdd: str) -> Optional[Path]:
    """The training file for a date given as YYYYMMDD (or YYYY-MM-DD), or None."""
    digits = yyyymmdd.replace("-", "")
    path = Path(directory) / f"hrrr_{digits}_12z_f04-15.nc"
    return path if path.is_file() else None
