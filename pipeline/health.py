"""Data health: is each dataset actually up to date? Judged from the files on disk, not from a downloader's tracking file.

The status table (`pipeline/status.py`) reports what each puller's own manifest says. That lags the truth: restoring
the nightly bundles drops new files into cache/ without touching the HRRR/RTMA/Synoptic manifests, so those rows look
weeks stale while the data is there. This module reads the folders themselves (names and sizes only - it never opens
a data file), finds the newest day, the missing days and anything oddly dated, and then says where the tracker and
the files disagree.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

# kind "daily": a new day is expected every day. "historical": no longer produced, so age says nothing.
DATASETS: List[dict] = [
    {"key": "observations", "label": "Station observations", "rel": "archive/raw_data", "exts": {".json"}, "kind": "daily", "source": "synoptic",
     "why": "Hourly readings from weather stations (Synoptic). Fuel-moisture models are scored against these."},
    {"key": "hrrr", "label": "HRRR weather forecasts", "rel": "cache/hrrr", "exts": {".nc"}, "kind": "daily", "source": "hrrr",
     "why": "The main weather model (cropped to Missouri). Most training tables are built from it."},
    {"key": "rtma", "label": "RTMA weather analyses", "rel": "cache/rtma", "exts": {".nc"}, "kind": "daily", "source": "rtma",
     "why": "What the weather actually was, hour by hour. Only arrives inside the nightly bundles."},
    {"key": "ensemble", "label": "Ensemble forecast members", "rel": "cache/ensemble", "exts": {".nc", ".grib2", ".grb2"}, "kind": "daily", "source": None,
     "why": "HREF/REFS ensemble runs used by the ensemble fire-danger model."},
    {"key": "rrfs", "label": "RRFS forecasts", "rel": "cache/rrfs", "exts": {".nc"}, "kind": "daily", "source": "rrfs",
     "why": "NOAA's newer forecast model. Files named rrfs_... come from this computer's own capture (every 6 hours from 2026-08-12); "
            "a file named RRFS_... is from the website server's older map script."},
    {"key": "forecasts", "label": "Saved website forecasts", "rel": "archive/forecasts", "exts": {".json"}, "kind": "daily", "source": None,
     "why": "The forecasts the website published each day, kept to check how good they were."},
    # Capture-only models the server keeps for future training (api/services/data_capture). Nothing trains on them yet.
    {"key": "gefs", "optional": True, "label": "GEFS ensemble (mean + spread)", "rel": "cache/gefs", "exts": {".nc"}, "kind": "daily", "source": None,
     "why": "NOAA's global ensemble out to 7 days. Kept for training longer-range models; nothing uses it yet."},
    {"key": "nbm", "optional": True, "label": "NBM National Blend", "rel": "cache/nbm", "exts": {".nc"}, "kind": "daily", "source": None,
     "why": "NOAA's blend of many models, the baseline most forecasters compare against. Kept for training; nothing uses it yet."},
    {"key": "mrms", "optional": True, "label": "MRMS radar rainfall", "rel": "cache/mrms", "exts": {".nc"}, "kind": "daily", "source": None,
     "why": "Hourly radar-based rainfall. Useful ground truth for rain; nothing uses it yet."},
    {"key": "bundles", "label": "Nightly bundles (downloaded)", "rel": "r2_pull/day-archive", "exts": {".zip"}, "kind": "daily", "source": "day_restore", "by_folder": True,
     "why": "One zip bundle per night from the server. They are unpacked into the folders above by 'Restore nightly bundles'."},
    {"key": "legacy_zips", "label": "Older daily zips", "rel": "archive_zips", "exts": {".zip"}, "kind": "historical", "source": "archives",
     "why": "The old daily archive format. No longer produced, so it ending is expected."},
]

_DATE = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)|(?<!\d)(20\d{2})-(\d{2})-(\d{2})(?!\d)")
_SKIP = ("manifest", ".bak", ".part", ".tmp", "ledger", "receipt")
CACHE_SECONDS = 300
_cache: Dict[str, object] = {"at": 0.0, "data": None}


def parse_date(text: str) -> Optional[date]:
    m = _DATE.search(text or "")
    if not m:
        return None
    g = [x for x in m.groups() if x]
    try:
        return date(int(g[0]), int(g[1]), int(g[2]))
    except ValueError:
        return None


def _ranges(days: List[date]) -> List[dict]:
    out: List[dict] = []
    for d in sorted(days):
        if out and (d - date.fromisoformat(out[-1]["end"])).days == 1:
            out[-1]["end"] = d.isoformat()
            out[-1]["days"] += 1
        else:
            out.append({"start": d.isoformat(), "end": d.isoformat(), "days": 1})
    return out


def scan_folder(spec: dict, root: Path) -> Optional[dict]:
    """Day -> file count for one dataset folder (names and sizes only)."""
    base = root.joinpath(*spec["rel"].split("/"))
    if not base.is_dir():
        return None
    days: Dict[date, int] = {}
    files = size = undated = 0
    newest_mtime = 0.0
    stack = [(base, None)]
    while stack:
        folder, folder_date = stack.pop()
        try:
            with os.scandir(folder) as it:
                entries = list(it)
        except OSError:
            continue
        for e in entries:
            name = e.name.lower()
            if name.startswith("._") or any(s in name for s in _SKIP):
                continue          # "._x" files are macOS metadata droppings from copying via a Mac-touched drive, not data
            try:
                if e.is_dir(follow_symlinks=False):
                    stack.append((Path(e.path), parse_date(e.name) if spec.get("by_folder") else folder_date))
                    continue
                if os.path.splitext(name)[1] not in spec["exts"]:
                    continue
                st = e.stat()
            except OSError:
                continue
            files += 1
            size += st.st_size
            newest_mtime = max(newest_mtime, st.st_mtime)
            d = folder_date or parse_date(e.name)
            if d is None:
                undated += 1
            else:
                days[d] = days.get(d, 0) + 1
    return {"days": days, "files": files, "bytes": size, "undated": undated, "newest_mtime": newest_mtime}


def judge(spec: dict, scanned: Optional[dict], today: date) -> dict:
    out = {"key": spec["key"], "label": spec["label"], "why": spec["why"], "kind": spec["kind"], "folder": spec["rel"],
           "files": 0, "gb": 0.0, "first": None, "last": None, "age_days": None, "status": "missing", "headline": "", "notes": [],
           "last_30": [], "present_last_30": 0, "missing_ranges": [], "newest_file_written": None, "problems": 0}
    if scanned is None:
        if spec.get("optional"):
            out["status"], out["headline"] = "not_started", "Not collected yet"
            out["notes"].append({"level": "info", "text": "The server has not started keeping this model yet (it begins once the "
                                 "data-capture job is deployed). Nothing is wrong."})
            return out
        out["headline"] = "Folder not found"
        out["notes"].append({"level": "bad", "text": f"{spec['rel']} does not exist in the data folder."})
        out["problems"] = 1
        return out
    days = scanned["days"]
    out["files"], out["gb"], out["undated"] = scanned["files"], round(scanned["bytes"] / 1e9, 2), scanned["undated"]
    if scanned["newest_mtime"]:
        out["newest_file_written"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(scanned["newest_mtime"]))
    if not days and spec.get("optional"):
        out["status"], out["headline"] = "not_started", "Not collected yet"
        return out
    if not days:
        out["status"], out["headline"] = "empty", "No dated files"
        out["notes"].append({"level": "warn", "text": "The folder has no files with a date in their name."})
        out["problems"] = 1
        return out
    ordered = sorted(days)
    first, last = ordered[0], ordered[-1]
    out.update(first=first.isoformat(), last=last.isoformat(), age_days=(today - last).days)

    # Oddly dated files: from the future, or earlier than the source could possibly exist.
    # File names carry UTC dates, so on a Central evening today's newest file is already tomorrow's date: one day ahead is normal.
    future = [d for d in ordered if d > today + timedelta(days=1)]
    if future:
        out["notes"].append({"level": "bad", "text": f"{len(future)} day(s) dated in the future, newest {future[-1]} - the date in a file name is wrong."})
    earliest = date.fromisoformat(spec["earliest"]) if spec.get("earliest") else None
    if earliest:
        early = [d for d in ordered if d < earliest]
        if early:
            out["notes"].append({"level": "warn", "text": f"{sum(days[d] for d in early)} file(s) dated before {earliest} (e.g. {early[0]}), "
                                 f"but this data does not exist before then - likely mis-dated or mis-named."})
    if scanned["undated"]:
        out["notes"].append({"level": "info", "text": f"{scanned['undated']} file(s) have no date in their name, so they are not counted by day."})

    # The last 30 days, one cell each (oldest first).
    window = [today - timedelta(days=n) for n in range(29, -1, -1)]
    out["last_30"] = [{"date": d.isoformat(), "files": days.get(d, 0)} for d in window]
    out["present_last_30"] = sum(1 for d in window if d in days)

    if spec["kind"] == "historical":
        out["status"] = "historical"
        out["headline"] = f"Ends {last} (no longer produced)"
        return out

    # Missing days inside the recent history (last 90 days, but not before the data began).
    start = max(first, today - timedelta(days=90))
    missing = [start + timedelta(days=n) for n in range((min(last, today) - start).days + 1) if (start + timedelta(days=n)) not in days]
    out["missing_ranges"] = _ranges(missing)
    big = [r for r in out["missing_ranges"] if r["days"] >= 3]
    for r in big[-4:]:
        out["notes"].append({"level": "warn", "text": f"No data for {r['days']} days: {r['start']} to {r['end']}."})
    small = sum(r["days"] for r in out["missing_ranges"] if r["days"] < 3)
    if small:
        out["notes"].append({"level": "info", "text": f"{small} other scattered missing day(s) in the last 90 days."})

    lag = out["age_days"]
    if lag <= 2:
        out["status"], out["headline"] = "current", f"Up to date - newest {last}"
    elif lag <= 14:
        out["status"], out["headline"] = "behind", f"{lag} days behind - newest {last}"
    else:
        out["status"], out["headline"] = "stale", f"{lag} days behind - newest {last}"
    out["problems"] = sum(1 for n in out["notes"] if n["level"] in ("bad", "warn")) + (0 if out["status"] == "current" else 1)
    return out


def tracker_notes(rows: List[dict]) -> None:
    """Where a downloader's own manifest and the real files disagree by more than two days."""
    try:
        from pipeline.registry import DATA_SOURCES_BY_KEY
        from pipeline.status import source_status
    except Exception:  # noqa: BLE001 - the tracker is a bonus; never break the page
        return
    for row, spec in zip(rows, DATASETS):
        key = spec.get("source")
        if not key or key not in DATA_SOURCES_BY_KEY or not row["last"] or spec["key"] == "bundles":
            continue          # for bundles that record means "unpacked so far", which the waiting-bundles banner already covers
        try:
            tracked = parse_date(str(source_status(DATA_SOURCES_BY_KEY[key]).get("latest") or ""))
        except Exception:  # noqa: BLE001
            continue
        row["tracker_latest"] = tracked.isoformat() if tracked else None
        actual = date.fromisoformat(row["last"])
        if tracked is None:
            row["notes"].append({"level": "info", "text": f"The '{key}' downloader has no record. The files are what training reads, so this does not matter."})
        elif abs((actual - tracked).days) > 2:
            who = "behind" if tracked < actual else "ahead of"
            row["notes"].append({"level": "info", "text": f"The '{key}' downloader's own record says {tracked}, which is {who} the real files ({actual}). "
                                 "That record is only updated by that downloader, not when bundles are unpacked - trust the files."})


def waiting_bundles(rows: List[dict], by_day: Dict[str, Dict[date, int]]) -> Optional[dict]:
    """Bundle days that are downloaded but newer than anything unpacked into the RTMA cache (RTMA only comes from bundles)."""
    bundles, rtma = by_day.get("bundles"), by_day.get("rtma")
    if not bundles or not rtma:
        return None
    newest_unpacked = max(rtma)
    waiting = sorted(d for d in bundles if d > newest_unpacked)
    if not waiting:
        return None
    return {"days": [d.isoformat() for d in waiting], "count": len(waiting), "first": waiting[0].isoformat(), "last": waiting[-1].isoformat(),
            "newest_unpacked": newest_unpacked.isoformat(),
            "text": f"{len(waiting)} downloaded bundle day(s) ({waiting[0]} to {waiting[-1]}) are newer than the newest unpacked data ({newest_unpacked}). "
                    "Run 'Restore nightly bundles' to unpack them.",
            "fix": {"kind": "source", "key": "day_restore", "label": "Unpack them now"}}


LEDGER_NAME = "ledger.json"


def ledger_from(by_day: Dict[str, Dict[date, int]], rows: List[dict], root: Path, today: date) -> dict:
    """The data ledger: for every dataset, which days have how many files. This is the record training gates read."""
    datasets = {}
    for row in rows:
        days = by_day.get(row["key"], {})
        datasets[row["key"]] = {"first": row["first"], "last": row["last"], "files": row["files"], "status": row["status"],
                                "days": {d.isoformat(): n for d, n in sorted(days.items())}}
    return {"version": 1, "root": str(root), "today": today.isoformat(), "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "datasets": datasets}


def write_ledger(ledger: dict, root: Path) -> Optional[Path]:
    """Save <root>/ledger.json atomically. A failure to save never breaks a scan."""
    path = Path(root) / LEDGER_NAME
    try:
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(ledger), encoding="utf-8")
        tmp.replace(path)
        return path
    except OSError:
        return None


def read_ledger(root: Optional[Path] = None) -> Optional[dict]:
    try:
        data = json.loads((Path(root or paths.DATA_ROOT) / LEDGER_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("datasets"), dict) else None


def build(root: Optional[Path] = None, today: Optional[date] = None, save_ledger: bool = False, with_ledger: bool = False) -> dict:
    started = time.time()
    root = Path(root or paths.DATA_ROOT)
    today = today or date.today()
    rows, by_day = [], {}
    for spec in DATASETS:
        scanned = scan_folder(spec, root)
        if scanned:
            by_day[spec["key"]] = scanned["days"]
        rows.append(judge(spec, scanned, today))
    tracker_notes(rows)
    ledger = ledger_from(by_day, rows, root, today)
    if save_ledger and root.is_dir():
        write_ledger(ledger, root)
    waiting = waiting_bundles(rows, by_day)
    daily = [r for r in rows if r["kind"] == "daily" and r["status"] != "not_started"]
    counts = {s: sum(1 for r in daily if r["status"] == s) for s in ("current", "behind", "stale", "missing", "empty")}
    attention = [r for r in daily if r["status"] != "current" or any(n["level"] in ("bad", "warn") for n in r["notes"])]
    if not root.is_dir():
        level, title = "bad", f"The data folder does not exist: {root}"
    elif waiting or counts["stale"] or counts["missing"]:
        level, title = "bad" if counts["stale"] or counts["missing"] else "warn", f"{len(attention)} of {len(daily)} datasets need attention"
    elif attention:
        level, title = "warn", f"{len(attention)} of {len(daily)} datasets have something to look at"
    else:
        level, title = "good", f"All {len(daily)} daily datasets are up to date"
    return {"root": str(root), "today": today.isoformat(), "summary": {"level": level, "title": title, "counts": counts},
            "datasets": rows, "waiting": waiting, "scanned_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - started, 1),
            **({"ledger": ledger} if with_ledger else {})}


def cached(refresh: bool = False) -> dict:
    """The scan result, rescanned at most every five minutes unless asked (a scan walks tens of thousands of names)."""
    if refresh or _cache["data"] is None or time.time() - float(_cache["at"]) > CACHE_SECONDS or _cache["data"]["root"] != str(paths.DATA_ROOT):
        _cache["data"], _cache["at"] = build(save_ledger=True), time.time()
    return _cache["data"]  # type: ignore[return-value]


def cloudflare(url: Optional[str] = None, timeout: float = 4.0) -> dict:
    """Ask the running Data Manager how much Cloudflare space is safe to free (it owns the R2 inventory and the checks)."""
    base = (url or os.getenv("SMF_MANAGER_URL") or "http://127.0.0.1:8765").rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/cloudflare/summary", timeout=timeout) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return {"state": "old_manager", "url": base,
                    "text": "The Data Manager is running, but it is an older version without the Cloudflare tab. Close it and start it again (F:\\SMF_Data\\run.bat)."}
        return {"state": "error", "url": base, "text": f"The Data Manager answered with an error ({error.code})."}
    except (urllib.error.URLError, OSError, ValueError):
        return {"state": "offline", "url": base, "text": "The Data Manager is not running. Start it (F:\\SMF_Data\\run.bat) to compare with Cloudflare and free space."}
    total = data.get("total") or {}
    return {"state": "ok", "url": base, "has_inventory": data.get("has_inventory", False), "stale": data.get("stale", True),
            "age_seconds": data.get("age_seconds"), "r2_bytes": total.get("r2_bytes", 0), "r2_files": total.get("r2_files", 0),
            "local_bytes": total.get("local_bytes", 0), "only_r2_bytes": total.get("only_r2_bytes", 0),
            "free_bytes": total.get("free_bytes", 0), "free_files": total.get("free_files", 0),
            "free_size_only_bytes": total.get("free_size_only_bytes", 0), "groups": data.get("groups", {})}
