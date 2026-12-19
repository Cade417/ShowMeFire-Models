#!/usr/bin/env python3
"""Materialize nightly day-archive bundles into the cache/ + archive/ folders
the training scripts read - zero network calls, zero R2 credentials, since the
bundles were already pulled to <SMF_DATA_ROOT>/r2_pull/day-archive/ (by the SMF
Data Manager or scripts/migration/r2_pull.py).

Layout, from api/services/day_archive.py:

    day-archive/<YYYY-MM-DD>/manifest.json
    day-archive/<YYYY-MM-DD>/<component>.zip     (hrrr, rtma, ensemble, observations, forecasts, ...)

Every member is named by its path relative to the data root
(`cache/rtma/rtma_20261011_09z.nc`, `archive/raw_data/raw_data_20261011.json`),
and the manifest records each member's sha256, so a restore verifies every file
for free. Only members under the training-input prefixes below are extracted -
derived GIS products, beta forecasts, map zips etc. are skipped.

Unlike pipeline/r2_restore.py (the older data-v2/objects layout, hrrr/rrfs/
observations only) this also covers RTMA and the ensemble members.

Never overwrites: a destination file that already exists is left alone, and one
whose size differs from the bundle's is reported as "differs" rather than
replaced (the backfill scripts' own validators decide what is good). Members
over MAX_CROPPED_NC_BYTES are refused, same guard as pipelines/unpack_archive_zip.py
- a full-CONUS HRRR file must never replace a Missouri-cropped cache file.

Usage:
    python -m pipeline.day_restore
    python -m pipeline.day_restore --dry-run
    python -m pipeline.day_restore --only rtma,ensemble --start 2026-10-01 --end 2026-10-31
    python -m pipeline.day_restore --source F:/SMF_Data/data/r2_pull/day-archive
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

PULL_ROOT = paths.DATA_ROOT / "r2_pull"
DAY_ARCHIVE_DIR = PULL_ROOT / "day-archive"
MANIFEST_PATH = paths.DATA_ROOT / "day_restore_manifest.json"

# Component zip name -> the data-root-relative prefixes whose members are
# training input. Anything outside these is never extracted.
COMPONENT_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "hrrr": ("cache/hrrr/",),
    "rrfs": ("cache/rrfs/",),
    "rtma": ("cache/rtma/",),
    "ensemble": ("cache/ensemble/",),
    "observations": ("archive/raw_data/",),
    "forecasts": ("archive/forecasts/",),
    # Capture-only models the server keeps for future training (api/services/data_capture). Same folder layout, so they
    # restore straight into cache/<model>/ and show up on the Data health tab.
    "gefs": ("cache/gefs/",),
    "nbm": ("cache/nbm/",),
    "mrms": ("cache/mrms/",),
}
MAX_CROPPED_NC_BYTES = 100 * 1024 * 1024  # see module docstring / unpack_archive_zip.py


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        return {"version": 1, "restored": {}}
    try:
        value = json.loads(MANIFEST_PATH.read_text())
        if value.get("version") != 1:
            raise ValueError("unsupported manifest schema")
        return value
    except Exception:
        return {"version": 1, "restored": {}}


def write_manifest(manifest: dict) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    temp = MANIFEST_PATH.with_suffix(".json.tmp")
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    temp.replace(MANIFEST_PATH)


def _safe_destination(member_name: str, data_root: Path) -> Optional[Path]:
    """The member's path under data_root, or None if it is absolute / escapes the root."""
    pure = PurePosixPath(member_name)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        return None
    destination = (data_root / Path(*pure.parts)).resolve()
    try:
        destination.relative_to(data_root.resolve())
    except ValueError:
        return None
    return destination


def _allowed(component: str, member_name: str) -> bool:
    # Case-insensitive: the server archives RRFS under `cache/RRFS/` while the prefix here is `cache/rrfs/`, and a
    # case-sensitive match silently skipped every such member.
    name = member_name.replace("\\", "/").lower()
    return any(name.startswith(prefix.lower()) for prefix in COMPONENT_PREFIXES.get(component, ()))


def iter_days(source: Path, start: Optional[str] = None, end: Optional[str] = None) -> Iterator[Path]:
    if not source.is_dir():
        return
    for day_dir in sorted(source.iterdir()):
        if not day_dir.is_dir() or not (day_dir / "manifest.json").is_file():
            continue
        if (start and day_dir.name < start) or (end and day_dir.name > end):
            continue
        yield day_dir


def restore_day(day_dir: Path, components: List[str], data_root: Path, dry_run: bool, restored: dict,
                *, verify_existing: bool = False) -> dict:
    counts = {"copied": 0, "already_present": 0, "differs": 0, "refused_oversized": 0,
              "mismatched": 0, "skipped_unlisted": 0, "missing_zip": 0}
    manifest = json.loads((day_dir / "manifest.json").read_text())
    for component in components:
        info = manifest.get("components", {}).get(component)
        zip_path = day_dir / f"{component}.zip"
        if not info or info.get("status") != "present":
            continue
        if not zip_path.is_file():
            counts["missing_zip"] += 1
            continue
        expected = {member["name"]: member for member in info.get("members", [])}
        with zipfile.ZipFile(zip_path) as archive:
            if verify_existing:
                listed = {entry.filename for entry in archive.infolist() if not entry.is_dir()}
                counts["mismatched"] += sum(_allowed(component, name) for name in expected.keys() - listed)
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                if not _allowed(component, entry.filename):
                    counts["skipped_unlisted"] += 1
                    continue
                destination = _safe_destination(entry.filename, data_root)
                member = expected.get(entry.filename)
                if destination is None or member is None:
                    # Not in the manifest (or unsafe path): never extract what can't be verified.
                    counts["skipped_unlisted"] += 1
                    continue
                if entry.filename.endswith(".nc") and entry.file_size > MAX_CROPPED_NC_BYTES:
                    counts["refused_oversized"] += 1
                    continue
                if destination.exists():
                    matches = destination.stat().st_size == entry.file_size
                    if matches and verify_existing:
                        matches = sha256(destination) == member["sha256"]
                    counts["already_present" if matches else "differs"] += 1
                    if matches and verify_existing:
                        restored[str(destination)] = {"status": "complete", "day": day_dir.name, "component": component,
                                                      "sha256": member["sha256"]}
                    elif verify_existing:
                        restored[str(destination)] = {"status": "failed", "day": day_dir.name, "component": component,
                                                      "expected": member["sha256"]}
                    continue
                if dry_run:
                    counts["copied"] += 1
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                temp = destination.with_suffix(destination.suffix + ".restore.tmp")
                digest = hashlib.sha256()
                try:
                    with archive.open(entry) as source, open(temp, "wb") as output:
                        for block in iter(lambda: source.read(1024 * 1024), b""):
                            digest.update(block)
                            output.write(block)
                except Exception:
                    temp.unlink(missing_ok=True)
                    raise
                if digest.hexdigest() != member["sha256"]:
                    temp.unlink(missing_ok=True)
                    counts["mismatched"] += 1
                    restored[str(destination)] = {"status": "failed", "day": day_dir.name, "component": component,
                                                   "expected": member["sha256"], "actual": digest.hexdigest()}
                    continue
                temp.replace(destination)
                restored[str(destination)] = {"status": "complete", "day": day_dir.name, "component": component,
                                               "sha256": member["sha256"],
                                               "restored_at": datetime.now(timezone.utc).isoformat()}
                counts["copied"] += 1
    counts["complete_bundle"] = bool(manifest.get("complete"))
    return counts


def restore(source: Path = DAY_ARCHIVE_DIR, only: Optional[List[str]] = None, start: Optional[str] = None,
            end: Optional[str] = None, limit: Optional[int] = None, dry_run: bool = False,
            data_root: Path = paths.DATA_ROOT) -> dict:
    components = only or list(COMPONENT_PREFIXES)
    unknown = [name for name in components if name not in COMPONENT_PREFIXES]
    if unknown:
        raise ValueError(f"Unknown component(s) for day restore: {unknown} (known: {list(COMPONENT_PREFIXES)})")

    manifest = read_manifest()
    restored = manifest.setdefault("restored", {})
    totals = {"days": 0, "incomplete_days": [], "copied": 0, "already_present": 0, "differs": 0,
              "refused_oversized": 0, "mismatched": 0, "skipped_unlisted": 0, "missing_zip": 0}
    for day_dir in iter_days(source, start, end):
        if limit is not None and totals["days"] >= limit:
            break
        counts = restore_day(day_dir, components, data_root, dry_run, restored)
        totals["days"] += 1
        if not counts.pop("complete_bundle"):
            totals["incomplete_days"].append(day_dir.name)
        for key, value in counts.items():
            totals[key] += value
    if not dry_run:
        write_manifest(manifest)
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DAY_ARCHIVE_DIR,
                        help=f"Directory holding <day>/manifest.json + component zips (default: {DAY_ARCHIVE_DIR})")
    parser.add_argument("--only", help=f"Comma-separated components (default: all of {list(COMPONENT_PREFIXES)})")
    parser.add_argument("--start", help="First day to restore, YYYY-MM-DD")
    parser.add_argument("--end", help="Last day to restore, YYYY-MM-DD")
    parser.add_argument("--limit", type=int, help="Restore at most this many days")
    parser.add_argument("--workers", type=int, help="Accepted for pipeline compatibility; unused (local file work)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.source.is_dir():
        print(f"No day-archive mirror found at {args.source} - nothing to restore "
              f"(pull it with the SMF Data Manager or scripts/migration/r2_pull.py first).")
        return 0

    totals = restore(source=args.source, only=args.only.split(",") if args.only else None, start=args.start,
                     end=args.end, limit=args.limit, dry_run=args.dry_run)
    print(f"days={totals['days']} copied={totals['copied']} already_present={totals['already_present']} "
          f"differs={totals['differs']} refused_oversized={totals['refused_oversized']} "
          f"mismatched={totals['mismatched']} missing_zip={totals['missing_zip']} "
          f"skipped_not_training_input={totals['skipped_unlisted']}")
    if totals["incomplete_days"]:
        print(f"NOTE: {len(totals['incomplete_days'])} day bundle(s) are marked incomplete in their manifest "
              f"(restored whatever components were present): {', '.join(totals['incomplete_days'][:5])}"
              + (" ..." if len(totals["incomplete_days"]) > 5 else ""))
    if totals["differs"]:
        print(f"NOTE: {totals['differs']} destination file(s) differ in size from the bundle and were left untouched.")
    if totals["mismatched"]:
        print(f"WARNING: {totals['mismatched']} member(s) failed their manifest sha256 - see {MANIFEST_PATH}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
