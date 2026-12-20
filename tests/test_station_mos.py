from datetime import date
import json
import numpy as np
import pandas as pd
import pytest

from fire_weather_hybrid import station_mos as mos, train_station_mos as training
from pipeline import frozen_test


def test_station_contract_ignores_observations_and_rejects_duplicates():
    fc = {"time": "2026-04-03T16:00:00Z", "temp_c": 26, "wind_speed_ms": 8,
          "fuel_moisture": 6, "rh": 24, "precip_available": False,
          "precip_mm": 0, "precip_interval_mm": 0, "precip_interval_hours": 4,
          "observed_temp_c": 90}
    payload = {"run_date": "2026-04-03T12:00:00Z", "stations": {"AA": {"forecasts": [fc]}}}
    row, = mos.station_rows(payload)
    assert "observed_temp_c" not in row and np.isnan(row["rain_rate"]) and np.isnan(row["rain_mm"])
    fc["precip_available"], fc["precip_interval_mm"] = True, 8
    assert mos.station_rows(payload)[0]["rain_rate"] == 2
    payload["stations"]["AA"]["forecasts"].append(fc)
    with pytest.raises(ValueError, match="duplicate"):
        mos.station_rows(payload)
    with pytest.raises(ValueError, match="offset"):
        mos.utc("2026-04-03T12:00:00")


def synthetic():
    days = pd.date_range("2025-01-01", periods=300, tz="UTC")
    cycles = days.repeat(16) + pd.to_timedelta(np.tile([9]*8 + [12]*8, len(days)), unit="h")
    valid = days.repeat(16) + pd.to_timedelta(np.tile(np.arange(16, 24), len(days)*2), unit="h")
    rh = np.arange(len(valid)) % 30 + 20.
    return pd.DataFrame(dict(cycle=cycles, valid=valid, observed_at=valid, station_id="AA",
                             lead=(valid-cycles).total_seconds()/3600, temp_c=25., rh=rh, wind_speed_ms=6.,
                             fuel_moisture=8., obs_temp=26., obs_rh=rh+1, obs_wind=5., obs_fm=7.,
                             rain_rate=0., rain_mm=0., snow=False, published=1))


def test_forecast_trends_never_cross_gaps_or_cycles():
    frame = synthetic().loc[[0, 2, 3, 8]]
    x = mos.features(frame, ["AA"])
    assert x.change_rh.isna().tolist() == [True, True, False, True]
    assert x.loc[3, "change_rh"] == 1
    assert not any(c.startswith("obs") for c in x)
    weights = training.choose_weights(np.ones((3, 4)), np.ones((3, 4)), np.zeros((3, 4)))
    assert not weights.any()


def test_v3_reconstruction_uses_initial_state_and_forecast_rain():
    from scripts.reconstruct_spring_moisture import reconstruct
    cycle = pd.Timestamp("2025-03-14T12:00Z")
    times = [cycle + pd.Timedelta(hours=h) for h in (4, 5)]
    pairs = pd.DataFrame({"stid": ["AA", "AA"], "cycle_utc": [cycle, cycle], "valid_utc": times,
                          "lead_hours": [4, 5], "initial_fm10_pct": [8., 8.],
                          "initial_observed_at": [cycle-pd.Timedelta(hours=1)]*2,
                          "hrrr_temp_c": [25., 25.], "hrrr_rh_pct": [25., 25.], "obs_fm": [2., 50.]})
    observations = pd.DataFrame({"stid": ["AA", "AA"], "observed_at": [cycle, times[0]],
                                 "obs_temp": [20., 40.], "obs_rh": [30., 90.]})
    rain = pairs[["stid", "cycle_utc", "valid_utc"]].assign(forecast_rain_mm=[0., 2.])
    result = reconstruct(pairs, observations, rain)
    assert result.lag_fm10_pct.iloc[1] > result.lag_fm10_pct.iloc[0]
    altered = pairs.assign(obs_fm=[45., 1.])
    np.testing.assert_allclose(reconstruct(altered, observations, rain).lag_fm10_pct, result.lag_fm10_pct)
    with pytest.raises(ValueError, match="before"):
        reconstruct(pairs.assign(initial_observed_at=times[0]), observations, rain)


def test_fit_reload_and_frozen_calendar(tmp_path, monkeypatch):
    frame = synthetic()
    parts = training.partitions(frame)
    dates = {key: set(frame.cycle[mask].dt.date) for key, mask in parts.items()}
    roles = frozen_test.roles(frame.cycle.dt.date, date(2025, 10, 27))
    for key, days in dates.items():
        assert {roles[day] for day in days} == ({"test"} if key == "frozen" else {"train"})
    for a, b in zip(("fit", "validation", "calibration"), ("validation", "calibration", "forward")):
        assert (min(dates[b]) - max(dates[a])).days > 2
    monkeypatch.setattr(training, "build_panel", lambda root: (frame, {"AA": "SGF"}, 0))
    dest = tmp_path / "candidate"
    training.train(tmp_path, dest)
    report = json.loads((dest / "evaluation.json").read_text())
    assert report["forward"]["overall"]["wind_speed_ms"]["mos"]["mae"] < .01
    model = mos.StationMOS(dest, training.RULE_SPEC, training.category_vectorized)
    from fire_weather_hybrid.audit_station_detection import audit, boundary_checks
    checks = boundary_checks(model)
    assert all(r["review"] == r["boundary"] for r in checks if r["case"] == "inside")
    with pytest.raises(ValueError, match="calibration"):
        audit(tmp_path, dest, date(2025, 1, 1), date(2025, 1, 2))
    assert model.meta["detector"] == mos.DETECTOR
    assert report["forward"]["overall"]["Extreme"]["review"]["recall"] is None
    for decision in report["detector"]["tiers"].values():
        assert decision["added_false_alarms"] <= decision["added_false_alarm_limit"]
    inputs = frame.iloc[:12].copy()
    inputs.loc[0, "snow"] = True
    center, low, high, tier, probs = model.predict(inputs)
    assert (low <= high).all() and (np.diff(probs, axis=1) <= 0).all()
    assert tier[0] == 0 and not probs[0].any()
    assert (center[:, 1] <= 100).all()
    (dest / "temp_c.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        mos.StationMOS(dest, training.RULE_SPEC, training.category_vectorized)


def test_simultaneous_error_vectors_and_no_cross_hour_mixing():
    frame = synthetic().iloc[:2].copy()
    frame[["fuel_moisture", "rh", "wind_speed_ms"]] = [[8, 26, 7], [8, 22, 6]]
    # Windy errors occur only when RH also rises. Independent marginal extremes
    # would invent a Critical scenario at both hours.
    errors = np.array([[0, 4, 2], [0, -4, 0]])
    support = mos.scenario_support(frame, errors, training.category_vectorized, training.RULE_SPEC["thresholds"])
    assert (support[:, 1:] == 0).all()
    assert support[0, 0] == 1


def test_review_preserves_signals_and_escalates_only_for_review():
    from types import SimpleNamespace
    frame = synthetic().iloc[:6].copy()
    frame[["fuel_moisture", "rh", "wind_speed_ms"]] = [
        [9.1, 35, 6], [8, 26, 7], [7.1, 20, 12.5], [7.1, 20, 12.5], [17, 75, 2], [17, 75, 2]]
    frame.loc[3, "snow"] = True
    frame.loc[4, "published"] = 4
    frame.loc[5, "published"] = 0
    model = SimpleNamespace(meta={"detector": mos.DETECTOR}, thresholds=training.RULE_SPEC["thresholds"],
                            categorize=training.category_vectorized, cutoffs=np.full(3, .5),
                            dry_errors=np.array([[-1, -3, 1], [1, 3, -1]]))
    raw = mos.categories(frame[list(mos.FIELDS)].to_numpy(), model.categorize, model.thresholds)
    corrected = np.array([1, 1, 2, 3, 0, 0])
    direct, review, support = mos.detect(frame, raw, corrected, model)
    assert review.tolist() == [2, 3, 4, 0, 4, 0]
    assert direct.tolist() == [1, 2, 3, 0, 4, 0]
    assert (review >= direct).all() and not support[3].any()
    assert (np.diff(support, axis=1) <= 0).all()
    assert corrected.tolist() == [1, 1, 2, 3, 0, 0]
    probs = np.zeros((len(frame), 4))
    probs[0, 1] = .1
    assert mos.priority_mask(direct, review, corrected, probs).tolist() == [True, False, True, False, True, False]
    model.meta = {}
    assert (mos.detect(frame, raw, corrected, model)[1] == direct).all()
