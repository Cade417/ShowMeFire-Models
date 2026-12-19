"""fire_escape: features by hand, duplicate collapse, gridMET sampling on synthetic files, and a fit that must find a planted signal."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fire_escape import build_dataset as bd
from fire_escape import features as ft
from fire_escape import train


def test_feature_spec_is_consistent():
    assert len(ft.FEATURES) == len(set(ft.FEATURES)) == len(ft.MONOTONE)
    assert set(ft.MONOTONE) <= {-1, 0, 1}
    assert not {"lat", "lon", "year", "cause", "agency"} & set(ft.FEATURES)     # reporting artefacts, not danger
    assert set(ft.WEATHER_ONLY_FEATURES) < set(ft.FEATURES) and "frac_grass" not in ft.WEATHER_ONLY_FEATURES


def test_antecedent_precip_by_hand():
    rain = np.zeros(31)
    rain[-1] = 9.0          # the day itself
    rain[-2] = 1.0          # yesterday: below a rain day
    rain[-4] = 5.0          # three days before... a rain day, 3 days ago
    rain[0] = 20.0          # thirty days ago
    out = ft.antecedent_precip(rain)
    assert out["precip_day_mm"] == 9.0 and out["precip_1d_mm"] == 1.0
    assert out["precip_3d_mm"] == 6.0 and out["precip_7d_mm"] == 6.0 and out["precip_30d_mm"] == 26.0
    assert out["days_since_rain"] == 3.0
    assert ft.antecedent_precip(np.zeros(31))["days_since_rain"] == 30.0          # capped
    missing = np.zeros(31)
    missing[5] = np.nan
    assert np.isnan(ft.antecedent_precip(missing)["days_since_rain"])
    assert np.isnan(ft.antecedent_precip(missing)["precip_30d_mm"]) and ft.antecedent_precip(missing)["precip_7d_mm"] == 0.0


def test_midday_sun_exceeds_the_daily_mean_and_keeps_the_cloud_ratio():
    clear = ft.midday_solar_wm2(np.array([250.0]), np.array([38.5]), np.array([80]))
    cloudy = ft.midday_solar_wm2(np.array([125.0]), np.array([38.5]), np.array([80]))
    assert 600 < clear[0] < 1000
    assert cloudy[0] == pytest.approx(clear[0] / 2)


def test_cured_fraction_follows_the_season():
    winter, summer = ft.cured_fraction(np.array([15.0, 166.0]))
    assert winter == pytest.approx(1.0) and summer == pytest.approx(0.0, abs=0.01)


def test_fuel_fractions():
    window = np.array([[102, 102, 186, 93, -9999, -9999], [-9999] * 6])
    out = ft.fuel_fractions(window)
    assert out["frac_grass"][0] == 0.5 and out["frac_timber"][0] == 0.25 and out["frac_nonburnable"][0] == 0.25
    assert np.isnan(out["frac_grass"][1])


def test_assemble_gives_every_feature_and_pfdi_responds_to_the_weather():
    n = 2
    out = ft.assemble(tmax_c=np.array([25.0, 15.0]), rh_min=np.array([20.0, 70.0]), rh_max=np.array([60.0, 95.0]),
                      wind_ms=np.array([8.0, 2.0]), vpd_kpa=np.array([2.0, 0.4]), srad_wm2=np.array([240.0, 80.0]),
                      precip_window_mm=np.zeros((n, 31)), fm100_prev=np.array([10.0, 20.0]), fm1000_prev=np.array([14.0, 22.0]),
                      erc_prev=np.array([40.0, 5.0]), lat_deg=np.array([38.0, 38.0]), day_of_year=np.array([75, 75]))
    assert tuple(out) == ft.FEATURES and all(values.shape == (n,) for values in out.values())
    assert out["pfdi_flame_ft"][0] > out["pfdi_flame_ft"][1] and out["pfdi_fm1"][0] < out["pfdi_fm1"][1]
    assert np.isnan(out["frac_grass"]).all()                                      # no fuel window given


def test_duplicates_collapse_to_the_largest_report():
    fires = pd.DataFrame({
        "fod_id": [1, 2, 3, 4], "acres": [5.0, 40.0, 2.0, 9.0],
        "lat": [37.0, 37.005, 37.0, 38.0], "lon": [-92.0, -92.0, -92.0, -92.0],
        "date": pd.to_datetime(["2015-03-01", "2015-03-01", "2015-03-02", "2015-03-01"])})
    kept = bd.collapse_duplicates(fires)
    assert sorted(kept["fod_id"]) == [2, 3, 4]              # 1 and 2 are one fire; 3 is another day; 4 is 110 km away


def test_gridmet_sampling_crosses_the_year_boundary(tmp_path):
    lat, lon = np.array([40.0, 39.0, 38.0]), np.array([-94.0, -93.0])
    for year, days in ((1991, 365), (1992, 366)):
        day = np.arange(f"{year}-01-01", f"{year + 1}-01-01", dtype="datetime64[D]").astype("datetime64[ns]")
        values = (np.arange(days)[:, None, None] + (year - 1991) * 1000 + np.zeros((1, 3, 2))) + np.arange(3)[None, :, None] * 0.1
        xr.Dataset({"precipitation_amount": (("day", "lat", "lon"), values)}, {"day": day, "lat": lat, "lon": lon}
                   ).to_netcdf(tmp_path / f"pr_{year}.nc")
    grid = bd.GridMet(tmp_path)
    row, col, inside = grid.cells([39.1, 50.0], [-93.2, -93.0])
    assert (row[0], col[0], bool(inside[0]), bool(inside[1])) == (1, 1, True, False)
    out = grid.sample("pr", row[:1], col[:1], np.array(["1992-01-01"], dtype="datetime64[D]"), (-1, 0, 1))
    np.testing.assert_allclose(out[0], [364 + 0.1, 1000 + 0.1, 1001 + 0.1])
    before_files = grid.sample("pr", row[:1], col[:1], np.array(["1991-01-01"], dtype="datetime64[D]"), (-1, 0))
    assert np.isnan(before_files[0, 0]) and before_files[0, 1] == pytest.approx(0.1)


def synthetic(n=6000, seed=3):
    """Escape depends on wind and humidity; everything else is noise."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.normal(size=n) for name in ft.FEATURES})
    frame["wind_ms"], frame["rh_min"] = rng.uniform(0, 12, n), rng.uniform(10, 90, n)
    frame["bi"] = rng.normal(size=n)
    frame["year"] = rng.integers(1992, 2021, n)
    frame["month"] = rng.integers(1, 13, n)
    frame["date"] = pd.to_datetime(frame["year"].astype(str) + "-06-01")
    logit = -3.0 + 0.35 * frame["wind_ms"] - 0.04 * (frame["rh_min"] - 50)
    frame["acres"] = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-logit)), 500.0, 1.0)
    return frame


def test_training_finds_a_planted_signal_and_respects_monotonicity(tmp_path):
    frame = synthetic()
    dataset = tmp_path / "fires.parquet"
    frame.to_parquet(dataset, index=False)
    report = train.run(dataset, tmp_path / "candidate", tmp_path / "report.json")
    body = report["targets"]["escape_100ac"]
    assert body["holdout"]["model"]["auc"] > 0.75 and body["cross_validation"]["model"]["auc"] > 0.75
    assert body["holdout"]["model"]["auc"] > body["holdout"]["monthly_rate"]["auc"] + 0.15       # month carries nothing here
    assert abs(body["holdout"]["model"]["mean_probability"] - body["holdout"]["model"]["rate"]) < 0.05   # calibrated
    top_two = list(body["feature_share_of_gain"])[:2]
    assert set(top_two) == {"wind_ms", "rh_min"}

    import json
    import xgboost as xgb
    bundle = json.loads((tmp_path / "candidate" / "bundle.json").read_text())
    spec = bundle["targets"]["escape_100ac"]
    booster = xgb.Booster(model_file=str(tmp_path / "candidate" / spec["model"]))
    base = frame[list(ft.FEATURES)].iloc[:200].copy()
    windier = base.assign(wind_ms=base["wind_ms"] + 3.0)
    drier = base.assign(rh_min=base["rh_min"] - 15.0)
    score = lambda rows: train.raw_score(booster, rows, ft.FEATURES, spec["trees"])
    assert np.all(score(windier) >= score(base) - 1e-6) and np.all(score(drier) >= score(base) - 1e-6)


def test_year_blocks_cover_every_year_once():
    blocks = train.year_blocks(range(1992, 2021))
    assert sorted(year for block in blocks for year in block) == list(range(1992, 2021))
    assert all(len(block) <= train.CV_BLOCK_YEARS for block in blocks)


# --- hourly airport observations ---------------------------------------------------------------------

def hourly(station, rows):
    """rows: (UTC time, relh, sknt, gust)."""
    return pd.DataFrame([{"station": station, "valid": when, "relh": rh, "sknt": wind, "gust": gust}
                         for when, rh, wind, gust in rows])


def test_station_day_is_the_local_afternoon_peak():
    from fire_escape import stations
    day = [(f"2015-03-10 {hour:02d}:54", 30.0 + hour, 10.0, np.nan) for hour in range(16, 24)]       # 10:54-17:54 CDT
    day[3] = ("2015-03-10 19:54", 18.0, 22.0, 35.0)                                                  # the peak, 14:54 CDT
    night = [("2015-03-11 07:54", 5.0, 60.0, 80.0)]                                                  # 02:54 CDT: not afternoon
    out = stations.daily_from_hourly(hourly("COU", day + night))
    assert len(out) == 1 and out.loc[0, "date"] == pd.Timestamp("2015-03-10")
    assert out.loc[0, "wind_peak_ms"] == pytest.approx(22.0 * stations.KT_TO_MS)
    assert out.loc[0, "gust_peak_ms"] == pytest.approx(35.0 * stations.KT_TO_MS)
    assert out.loc[0, "rh_min"] == 18.0


def test_station_day_without_a_gust_group_uses_the_peak_wind_and_drops_sensor_faults():
    from fire_escape import stations
    rows = [(f"2015-03-10 {hour:02d}:54", 40.0, 12.0, np.nan) for hour in range(16, 24)]
    rows[2] = ("2015-03-10 18:54", 40.0, 250.0, np.nan)                                              # impossible
    out = stations.daily_from_hourly(hourly("COU", rows))
    assert out.loc[0, "gust_peak_ms"] == out.loc[0, "wind_peak_ms"] == pytest.approx(12.0 * stations.KT_TO_MS)
    too_few = stations.daily_from_hourly(hourly("COU", rows[:3]))
    assert too_few.empty


def test_points_take_the_distance_weighted_mean_of_reporting_stations():
    from fire_escape import stations
    station_list = pd.DataFrame({"station": ["A", "B", "FAR"], "lat": [38.0, 38.0, 45.0], "lon": [-92.0, -91.0, -80.0]})
    day = pd.Timestamp("2015-03-10")
    daily = pd.DataFrame({"station": ["A", "B", "FAR", "A"], "date": [day, day, day, day + pd.Timedelta(days=1)],
                          "wind_peak_ms": [10.0, 20.0, 99.0, 4.0], "gust_peak_ms": [15.0, np.nan, 99.0, 6.0],
                          "rh_min": [20.0, 30.0, 99.0, 50.0]})
    dates = np.array(["2015-03-10", "2015-03-10", "2015-03-11", "2015-03-12"], dtype="datetime64[D]")
    out = stations.at_points(daily, station_list, [38.0, 38.0, 38.0, 38.0], [-92.0, -91.5, -92.0, -92.0], dates)
    assert out["wind_peak_ms"][0] == pytest.approx(10.0, abs=0.01)          # on top of A: B is 88 km away, weight 1/88^2
    assert out["wind_peak_ms"][1] == pytest.approx(15.0, abs=0.01)          # midway
    assert out["gust_peak_ms"][1] == pytest.approx(15.0)                    # B has no gust that day: A alone
    assert out["wind_peak_ms"][2] == pytest.approx(4.0)                     # next day only A reported
    assert np.isnan(out["wind_peak_ms"][3])                                 # nobody reported
    assert np.nanmax(out["wind_peak_ms"]) < 99                                 # the far station is out of range


def test_neris_reports_collapse_to_fires_and_outcomes():
    from fire_escape import neris
    reports = pd.DataFrame({
        "lat": [38.0, 38.004, 39.0], "lon": [-92.0, -92.0, -93.0], "date": pd.to_datetime(["2026-03-01"] * 3),
        "kind": ["VEGETATION_GRASS_FIRE", "WILDFIRE_WILDLAND", "VEGETATION_GRASS_FIRE"], "department": ["A", "B", "C"],
        "units": [2.0, 4.0, 1.0], "duration_s": [600.0, 9000.0, 300.0], "received_aid": [False, False, False],
        "acres": [np.nan, 25.0, np.nan]})
    fires = neris.collapse(reports)
    assert len(fires) == 2
    big = fires.loc[fires["units"].idxmax()]
    assert big["units"] == 6.0 and big["departments"] == 2 and big["acres"] == 25.0 and bool(big["wildland"])
    truth = neris.outcomes(fires).loc[fires["units"].idxmax()]
    assert truth["acres_10"] == 1.0 and truth["acres_40"] == 0.0 and truth["multi_agency"] == 1.0 and truth["units_5"] == 1.0
    other = neris.outcomes(fires).drop(fires["units"].idxmax()).iloc[0]
    assert np.isnan(other["acres_10"]) and other["multi_agency"] == 0.0


# --- county-days -------------------------------------------------------------------------------------

def test_county_days_take_the_largest_fire_of_the_day_and_zero_without_one():
    from fire_escape import county_days
    day = pd.Timestamp("2015-03-10")
    panel = pd.DataFrame({"fips": ["29019", "29019", "29510"], "date": [day, day + pd.Timedelta(days=1), day]})
    fires = pd.DataFrame({"lat": [38.95, 38.90, 20.0], "lon": [-92.33, -92.30, -92.0], "date": [day, day, day],
                          "acres": [3.0, 120.0, 999.0]})                   # two in Boone County, one outside Missouri
    out = county_days.attach_fires(panel, fires)
    assert out["acres"].tolist() == [120.0, 0.0, 0.0] and out["fires"].tolist() == [2, 0, 0]


def test_county_test_keeps_only_reporting_counties_in_the_window():
    from fire_escape import county_test
    days = pd.date_range("2025-12-30", "2026-01-03")
    panel = pd.DataFrame({"fips": ["A"] * 5 + ["B"] * 5, "date": list(days) * 2,
                          "neris_fires": [50, 50, 10, 10, 10] + [0, 0, 1, 0, 0]})
    window = county_test.reporting_window(panel)
    assert set(window.fips) == {"A"} and window.date.min() == pd.Timestamp("2026-01-01")   # A has 30 in the window, B has 1


def test_weather_only_training_writes_a_bundle_without_fuel_features(tmp_path):
    from fire_escape import predict
    frame = synthetic(4000)
    dataset = tmp_path / "panel.parquet"
    frame.to_parquet(dataset, index=False)
    train.run(dataset, tmp_path / "candidate", tmp_path / "report.json", ft.WEATHER_ONLY_FEATURES)
    bundle = predict.load_bundle(tmp_path / "candidate")
    assert bundle["features"] == list(ft.WEATHER_ONLY_FEATURES) and len(bundle["monotone"]) == len(bundle["features"])
    probability = predict.predict(bundle, frame.drop(columns=["frac_grass", "frac_timber", "frac_nonburnable", "canopy_cover_pct"]))
    assert set(probability) == set(train.THRESHOLDS) and all(((p >= 0) & (p <= 1)).all() for p in probability.values())


# --- publishing ---------------------------------------------------------------------------------------

def fake_release(root: Path) -> Path:
    for name in ("county", "fire"):
        (root / name).mkdir(parents=True)
        (root / name / "bundle.json").write_text('{"version": "fire-escape-1.0.0", "features": ["rh_min"], "targets": {}}')
        (root / name / "escape_10ac.json").write_text("{}")
    (root / "hrrr_adapter.json").write_text("{}")
    (root / "fuel_grid.npz").write_bytes(b"grid")
    return root


def test_release_archive_lists_every_file_and_the_tag_follows_the_content(tmp_path):
    import zipfile
    from fire_escape import publish
    release = fake_release(tmp_path / "release")
    archive, manifest = publish.build_archive(release, tmp_path / "out")
    assert manifest["tag"].startswith("fire_escape-v1.0.0-") and len(manifest["tag"]) == len("fire_escape-v1.0.0-") + 8
    assert set(publish.REQUIRED) <= set(manifest["files"]) and manifest["advisory_only"] is True
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == set(manifest["files"]) | {publish.MANIFEST_NAME}
    assert publish.build_manifest(release)["tag"] == manifest["tag"]                 # same files, same tag
    (release / "fuel_grid.npz").write_bytes(b"another grid")
    assert publish.build_manifest(release)["tag"] != manifest["tag"]                 # any change, a new tag
    (release / "hrrr_adapter.json").unlink()
    with pytest.raises(SystemExit):
        publish.build_manifest(release)
