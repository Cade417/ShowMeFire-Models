"""Chronological, episode-purged splits; frozen final evaluation remains separate."""
from __future__ import annotations
import numpy as np
import pandas as pd


def partitions(frame, *, purge_hours=48):
    init = pd.to_datetime(frame["issued_at"], utc=True)
    valid = pd.to_datetime(frame["valid_time"], utc=True)
    if (valid < init).any():
        raise ValueError("training forecast rows cannot predate issuance")
    if "available_at" not in frame or (pd.to_datetime(frame.available_at, utc=True) > init).any():
        raise ValueError("inputs require availability timestamps no later than issuance")
    # Five-day episode blocks prevent neighboring runs being split at random.
    episodes = init.dt.floor("5D")
    unique = np.sort(episodes.unique())
    if len(unique) < 10:
        raise ValueError("at least ten independent five-day episodes required")
    a, b = int(len(unique)*.7), int(len(unique)*.85)
    cut_a, cut_b = pd.Timestamp(unique[a]), pd.Timestamp(unique[b])
    gap = pd.Timedelta(hours=purge_hours)
    return {"train": np.asarray(valid < cut_a-gap),
            "calibration": np.asarray((init >= cut_a) & (valid < cut_b-gap)),
            "test": np.asarray(init >= cut_b)}


def rolling_folds(frame, mask, count=3, purge_hours=48):
    init = pd.to_datetime(frame.issued_at, utc=True)
    valid = pd.to_datetime(frame.valid_time, utc=True)
    episodes = np.sort(init[mask].dt.floor("5D").unique())
    for index in range(count):
        start = max(1, int(len(episodes)*(.4+index*.15)))
        stop = min(len(episodes)-1, int(len(episodes)*(.55+index*.15)))
        boundary = pd.Timestamp(episodes[start])
        end = pd.Timestamp(episodes[stop])+pd.Timedelta(days=5)
        yield (np.asarray(mask & (valid < boundary-pd.Timedelta(hours=purge_hours))),
               np.asarray(mask & (init >= boundary) & (init < end)))

