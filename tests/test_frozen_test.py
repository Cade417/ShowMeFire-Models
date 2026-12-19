"""The frozen test set: whole blocks, chosen once by rule, never trained on, the same answer on every run."""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from pipeline import frozen_test as ft


def table(days=300, start=date(2025, 7, 1), per_day=4, seed=0):
    rng = np.random.default_rng(seed)
    times = [pd.Timestamp(start + timedelta(days=d), tz="UTC") + pd.Timedelta(hours=6 * h) for d in range(days) for h in range(per_day)]
    n = len(times)
    return pd.DataFrame({"obs_time": times, "temp_c": rng.normal(15, 10, n), "rel_humidity": rng.uniform(20, 100, n),
                         "wind_speed_ms": rng.gamma(2, 2, n), "precip_24h": rng.gamma(0.4, 4, n) * (rng.random(n) < 0.25),
                         "target_fm": rng.uniform(4, 25, n)})


def role_map(frame, last=None):
    days = sorted({t.date() for t in frame["obs_time"]})
    return ft.roles(days, last or days[-1])


def test_exactly_one_block_in_four_is_a_test_block():
    roles = role_map(table(days=28 * 6 + 1, start=date(2025, 7, 7)))   # a Monday, so every block is whole
    tests = {d for d, r in roles.items() if r == "test"}
    blocks = {ft.block_start(d) for d in tests}
    assert 5 <= len(blocks) <= 7                                  # about one in four; the groups are anchored on the calendar, not the data
    step = ft.PARAMS["block_days"] * ft.PARAMS["group_blocks"]
    epoch = date.fromisoformat(ft.PARAMS["epoch"])
    assert len({(b - epoch).days // step for b in blocks}) == len(blocks)      # never two test blocks in one group
    assert all(len([d for d in tests if ft.block_start(d) == b]) == 7 for b in {ft.block_start(d) for d in tests})


def test_the_same_calendar_gives_the_same_roles_whatever_the_data_start():
    a = role_map(table(days=300, start=date(2025, 7, 1)))
    b = role_map(table(days=300, start=date(2025, 8, 20)))
    for day in set(a) & set(b):
        if a[day] != "pending" and b[day] != "pending":
            assert a[day] == b[day]


def test_roles_never_change_for_days_already_decided_when_data_is_added():
    early = role_map(table(days=200))
    later = role_map(table(days=260))
    for day, role in early.items():
        if role in ("test", "train") and day < date(2025, 7, 1) + timedelta(days=195):
            assert later[day] == role


def test_the_gap_days_either_side_of_a_test_block_are_not_trained_on():
    roles = role_map(table())
    for day, role in roles.items():
        if role == "test":
            for step in (1, 2):
                for neighbour in (day - timedelta(days=step), day + timedelta(days=step)):
                    assert roles.get(neighbour, "test") in ("test", "purge", "pending")


def test_an_unfinished_test_block_is_pending_then_joins_the_test_set():
    frame = table(days=300)
    days = sorted({t.date() for t in frame["obs_time"]})
    pending_block = next(b for b in {ft.block_start(d) for d in days} if ft.test_block_of_group(b) == b and b + timedelta(days=6) >= days[-1] - timedelta(days=1)
                         and b <= days[-1])
    cut = pending_block + timedelta(days=3)
    partial = ft.roles([d for d in days if d <= cut], cut)
    assert {partial[d] for d in partial if ft.block_start(d) == pending_block} == {"pending"}
    done = ft.roles(days + [days[-1] + timedelta(days=k) for k in range(1, 10)], days[-1] + timedelta(days=10))
    assert done[pending_block] == "test"


def test_split_masks_do_not_overlap_and_cover_the_table():
    frame = table()
    record = ft.load_or_create("x", frame, path=None) if False else ft.load_or_create("x", frame, path="nonexistent.json")
    parts = ft.split(frame, record)
    assert not (parts["train"] & parts["test"]).any()
    assert parts["test"].sum() > 0 and parts["train"].sum() > parts["test"].sum()
    assert parts["info"]["rows"]["test"] == int(parts["test"].sum())
    assert parts["test_days"] == sorted(set(parts["test_days"]))


def test_extreme_rows_follow_the_weather_not_the_answer():
    frame = table(days=400)
    thresholds = ft.fit_thresholds(frame)
    mask = ft.extreme_mask(frame, thresholds)
    assert 0.1 < mask.mean() < 0.5
    flipped = frame.assign(target_fm=frame["target_fm"].iloc[::-1].to_numpy())
    assert (ft.extreme_mask(flipped, thresholds) == mask).all()
    hot = frame.assign(temp_c=100.0)
    assert ft.extreme_mask(hot, thresholds).all()


def test_the_record_refuses_a_changed_rule_or_a_moved_sealed_block(tmp_path, monkeypatch):
    frame = table()
    path = tmp_path / "fm.json"
    record = ft.load_or_create("fm", frame, path=path)
    parts = ft.split(frame, record)
    ft.save(record, path)
    again = ft.load_or_create("fm", frame, path=path)
    assert again["id"] == record["id"] and again["sealed_blocks"] == record["sealed_blocks"]
    assert ft.split(frame, again)["test_days"] == parts["test_days"]
    altered = json.loads(path.read_text())
    altered["params"]["purge_days"] = 5
    path.write_text(json.dumps(altered))
    with pytest.raises(ft.FrozenTestError, match="differs from the code"):
        ft.load_or_create("fm", frame, path=path)
    altered["params"] = dict(ft.PARAMS)
    altered["sealed_blocks"] = ["2019-01-07"]
    path.write_text(json.dumps(altered))
    with pytest.raises(ft.FrozenTestError, match="no longer test blocks"):
        ft.split(frame, ft.load_or_create("fm", frame, path=path))


def test_too_little_data_is_a_plain_error():
    frame = table(days=20)
    with pytest.raises(ft.FrozenTestError, match="finished test day"):
        ft.split(frame, ft.load_or_create("x", frame, path="nonexistent.json"))
