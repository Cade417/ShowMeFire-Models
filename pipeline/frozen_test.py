"""The frozen test set: the same exam days for every model, past and future, that no model is ever trained on.

Why it exists. Weather on neighbouring days is nearly identical, so holding out random days makes a model look better than it
is (it has trained on yesterday and tomorrow). And a fresh random draw each run means the model in production has usually
already trained on the days a new model is tested on. So the test days are chosen ONCE, by rule, in whole blocks:

  * the calendar is cut into 7-day blocks (anchored on a fixed Monday, so they do not depend on when the data starts);
  * blocks are grouped four at a time, and in each group the block with the smallest hash of (seed, block start) is a TEST
    block: exactly one block in four (25%), at a random-looking but permanent position;
  * the PURGE_DAYS on each side of a test block are left out of training too, so a rolling feature (3-hour means, rain in the
    last 24 hours) cannot carry a test day's weather into a training row;
  * a test block that is still in progress is "pending": out of training, not yet scored. It joins the test set when it ends.

Nothing here is stored state that can drift: every day's role follows from the calendar, the seed and the data's last day, so a
re-run gives the same answer. `frozen_test.json` is the audit record (parameters, the extreme-weather thresholds, the sealed
blocks); if its parameters or an already-sealed block ever disagree with what the rule now says, it refuses to continue
instead of quietly moving the goalposts.

Typical vs extreme. A row is "extreme" when its WEATHER (the inputs known before the answer) sits in the tail of what has been
recorded: very dry or very humid air, very hot or very cold, strong wind, or heavy rain. Choosing by the answer instead would
flatter whichever model guesses low. The thresholds are fixed when the file is first made, so "extreme" means the same thing
for every model. Reports show typical and extreme error side by side and a balanced score that weights them 50/50; the test set
itself is not re-weighted, because extremes are rare and starving training of them would hurt the model.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

SCHEMA = "smf-frozen-test-1"
PARAMS = {"block_days": 7, "group_blocks": 4, "purge_days": 2, "seed": "smf-frozen-test-v1", "epoch": "2020-01-06"}
# Tails of the weather that count as extreme: column -> (lowest share, highest share); None skips that side.
# `positive_only` measures the tail among rows where it is above zero (rain is zero most of the time).
EXTREME_SPEC: List[dict] = [
    {"column": "rel_humidity", "low": 0.05, "high": 0.05},
    {"column": "temp_c", "low": 0.05, "high": 0.05},
    {"column": "wind_speed_ms", "low": None, "high": 0.05},
    {"column": "precip_24h", "low": None, "high": 0.10, "positive_only": True},
]
MIN_TEST_DAYS = 14


class FrozenTestError(Exception):
    """A problem with the frozen test set that the user can act on (printed as a plain message)."""


def _day(value) -> date:
    return value if isinstance(value, date) and not isinstance(value, datetime) else pd.Timestamp(value).date()


def block_start(day: date, params: dict = PARAMS) -> date:
    epoch = date.fromisoformat(params["epoch"])
    return epoch + timedelta(days=((day - epoch).days // params["block_days"]) * params["block_days"])


def _rank(start: date, params: dict) -> str:
    return hashlib.sha256(f"{params['seed']}:{start.isoformat()}".encode()).hexdigest()


def test_block_of_group(start: date, params: dict = PARAMS) -> date:
    """The one block of this block's group that is a test block (the smallest hash wins)."""
    step = params["block_days"]
    epoch = date.fromisoformat(params["epoch"])
    group = ((start - epoch).days // step) // params["group_blocks"]
    first = epoch + timedelta(days=group * params["group_blocks"] * step)
    blocks = [first + timedelta(days=n * step) for n in range(params["group_blocks"])]
    return min(blocks, key=lambda b: _rank(b, params))


def roles(days: Iterable[date], last_day: date, params: dict = PARAMS) -> Dict[date, str]:
    """{day: 'test' | 'pending' | 'purge' | 'train'} for every day given. `last_day` is the newest day with data: a block
    needs all its days strictly before it to count as finished (the newest day may be only partly in)."""
    days = sorted({_day(d) for d in days})
    step, purge = params["block_days"], params["purge_days"]
    tests: Dict[date, str] = {}                                   # block start -> 'test' | 'pending'
    for day in days:
        start = block_start(day, params)
        if start not in tests and test_block_of_group(start, params) == start:
            tests[start] = "test" if start + timedelta(days=step - 1) < last_day else "pending"
    out: Dict[date, str] = {}
    for day in days:
        start = block_start(day, params)
        if start in tests:
            out[day] = tests[start]
            continue
        role = "train"
        for test_start in (start - timedelta(days=step), start + timedelta(days=step)):          # the neighbouring blocks
            if test_block_of_group(test_start, params) == test_start:
                end = test_start + timedelta(days=step - 1)
                if 0 < (test_start - day).days <= purge or 0 < (day - end).days <= purge:
                    role = "purge"
        out[day] = role
    return out


# --- thresholds for "extreme weather" ------------------------------------------------------------------------

def fit_thresholds(frame: pd.DataFrame, spec: List[dict] = EXTREME_SPEC) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for item in spec:
        column = item["column"]
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if item.get("positive_only"):
            values = values[values > 0]
        if len(values) < 100:
            continue
        out[column] = {"low": float(values.quantile(item["low"])) if item.get("low") else None,
                       "high": float(values.quantile(1 - item["high"])) if item.get("high") else None,
                       "positive_only": bool(item.get("positive_only"))}
    return out


def extreme_mask(frame: pd.DataFrame, thresholds: Dict[str, dict]) -> np.ndarray:
    """True for rows whose weather is in a tail on any listed column."""
    mask = np.zeros(len(frame), dtype=bool)
    for column, limit in thresholds.items():
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            if limit.get("low") is not None:
                mask |= values <= limit["low"]
            if limit.get("high") is not None:
                mask |= values >= limit["high"]
    return mask


# --- the record file -----------------------------------------------------------------------------------------

def manifest_path(family: str) -> Path:
    import paths
    return Path(paths.DATA_ROOT) / "frozen_test" / f"{family}.json"


def _identity(params: dict, thresholds: dict) -> str:
    return hashlib.sha256(json.dumps({"params": params, "thresholds": thresholds}, sort_keys=True).encode()).hexdigest()[:8]


def load_or_create(family: str, frame: Optional[pd.DataFrame], time_column: str = "obs_time", path: Optional[Path] = None) -> dict:
    """The frozen-test record for a family: read it, or make it from `frame` the first time. Refuses a changed rule.
    `frame` may be None for a family that scores by day and has no weather columns to call extreme (no thresholds are made)."""
    path = Path(path) if path else manifest_path(family)
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("schema") != SCHEMA:
            raise FrozenTestError(f"{path} is not a {SCHEMA} file.")
        if record.get("params") != PARAMS:
            raise FrozenTestError(f"The frozen-test rule in {path} differs from the code (blocks, gap or seed). Changing it would move "
                                  "the exam days for every model; restore the old values or start a new family file on purpose.")
        return record
    thresholds = fit_thresholds(frame) if frame is not None else {}
    record = {"schema": SCHEMA, "family": family, "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "time_column": time_column, "params": dict(PARAMS), "extreme_thresholds": thresholds,
              "id": f"{family}-frozen-{_identity(PARAMS, thresholds)}", "sealed_blocks": []}
    return record


def seal(record: dict, role: Dict[date, str]) -> List[str]:
    """Check `role` against the blocks this record has already sealed, add the newly finished ones, and return the test days
    (ISO strings). Raises if a block sealed earlier is no longer a test block."""
    test_days = sorted(d.isoformat() for d, r in role.items() if r == "test")
    sealed = sorted({block_start(date.fromisoformat(d), record["params"]).isoformat() for d in test_days})
    previous = set(record.get("sealed_blocks") or [])
    changed = previous - set(sealed)
    if changed:
        raise FrozenTestError(f"Blocks sealed earlier are no longer test blocks ({', '.join(sorted(changed))}); the data or the rule changed. "
                              "Refusing to continue so no model is scored on a different exam.")
    record["sealed_blocks"] = sorted(previous | set(sealed))
    return test_days


def day_roles(family: str, days: Iterable, path: Optional[Path] = None, save_record: bool = True) -> Tuple[Dict[str, str], dict]:
    """({day (ISO string): 'train' | 'test' | 'purge' | 'pending'}, record) for a family that scores by day (no row table).
    The same rule, the same permanent blocks and the same refusal to change as `split`; the record is kept in the data folder."""
    parsed = {d if isinstance(d, str) else _day(d).isoformat(): _day(d) for d in days}
    if not parsed:
        raise FrozenTestError("There are no days to split.")
    record = load_or_create(family, None, path=path)
    role = roles(parsed.values(), max(parsed.values()), record["params"])
    seal(record, role)
    if save_record:
        save(record, path)
    return {iso: role[day] for iso, day in parsed.items()}, record


def split(frame: pd.DataFrame, record: dict, time_column: str = "obs_time") -> dict:
    """{'train': mask, 'test': mask, 'extreme': mask, 'test_days': [iso], 'info': {...}} for this table, and the
    record updated with the blocks now sealed (call `save` to keep it). Raises if a sealed block would change."""
    day_of_row = pd.to_datetime(frame[time_column], utc=True).dt.date.to_numpy()
    all_days = sorted(set(day_of_row))
    if not all_days:
        raise FrozenTestError("The training table has no rows.")
    last_day = all_days[-1]
    role = roles(all_days, last_day, record["params"])
    by_row = np.array([role[d] for d in day_of_row])
    test_days = seal(record, role)
    counts = {name: len({d for d, r in role.items() if r == name}) for name in ("train", "test", "purge", "pending")}
    if counts["test"] < MIN_TEST_DAYS:
        raise FrozenTestError(f"Only {counts['test']} finished test day(s) so far (need {MIN_TEST_DAYS}). Collect more data first.")
    extreme = extreme_mask(frame, record["extreme_thresholds"])
    test_mask = by_row == "test"
    return {"train": by_row == "train", "test": test_mask, "extreme": extreme, "test_days": test_days,
            "info": {"id": record["id"], "days": counts, "rows": {"train": int((by_row == "train").sum()), "test": int(test_mask.sum()),
                                                                  "test_extreme": int((extreme & test_mask).sum())},
                     "test_extreme_days": int(len({d for d, e, t in zip(day_of_row, extreme, test_mask) if e and t})),
                     "sealed_through": max(test_days) if test_days else None}}


def save(record: dict, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else manifest_path(record["family"])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def summary(info: dict) -> str:
    days, rows = info["days"], info["rows"]
    return (f"Frozen test set {info['id']}: {days['test']} test days ({rows['test']:,} rows, {rows['test_extreme']:,} in extreme weather), "
            f"{days['train']} training days ({rows['train']:,} rows), {days['purge']} gap days left out, {days['pending']} still in progress.")
