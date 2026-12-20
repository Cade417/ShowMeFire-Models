"""Shared station model output statistics (MOS) for DailyForecast archives."""
from __future__ import annotations

from datetime import datetime, timezone
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xgboost as xgb

from .moisture import equilibrium
from .trees import sha256

SCHEMA = "smf-station-mos-1"
FIELDS = ("temp_c", "rh", "wind_speed_ms", "fuel_moisture")
BOUNDS = np.array([[-40., 55.], [0., 100.], [0., 60.], [0., 60.]])
LEADS = {9: range(5, 19), 12: range(4, 16)}
MPS_TO_KNOTS = 1.9438444924406
NEIGHBORS = 200
DETECTOR = "joint-dry-errors-v1"
DANGER_FIELDS = ("fuel_moisture", "rh", "wind_speed_ms")
HIGH_TIERS = (2, 3, 4)
PRIORITY_SUPPORT = .10
RISK_SCHEMA = "historical-event-classifier-v1"
NEXGEN_ASSET_FILENAMES = {
    Path(name).stem: name for name in (
        "bundle.json", "evaluation.json", "calibration.npz", "detection.npz",
        *(f"{name}.json" for name in FIELDS), "historical_moisture.json",
        "risk_elevated.json", "risk_critical.json", "risk_analogs.npz",
        *(f"historical_weather_{name}.json" for name in FIELDS[:3]),
    )
}


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("station times must include a UTC offset")
    return stamp.astimezone(timezone.utc)


def number(value, low, high):
    if isinstance(value, (float, int)) and not isinstance(value, bool) and low <= value <= high:
        return float(value)
    return np.nan


def station_rows(payload):
    """Whitelist only predictors present in the actual forecast, never verification fields."""
    cycle = utc(payload["run_date"])
    if cycle.hour not in LEADS or cycle.minute or cycle.second or cycle.microsecond:
        raise ValueError("expected a 09Z or 12Z DailyForecast cycle")
    rows = []
    for station, point in payload["stations"].items():
        seen = set()
        for fc in point["forecasts"]:
            valid = utc(fc["time"])
            lead = (valid - cycle).total_seconds() / 3600
            if lead not in LEADS[cycle.hour] or lead in seen:
                raise ValueError(f"invalid or duplicate forecast hour for {station}")
            seen.add(lead)
            rain = number(fc.get("precip_interval_mm"), 0, 2000) if fc.get("precip_available") is True else np.nan
            duration = number(fc.get("precip_interval_hours"), 1, lead)
            rows.append({
                "station_id": station, "cycle": cycle, "valid": valid, "lead": lead,
                **{name: number(fc.get(name), *limits) for name, limits in zip(FIELDS, BOUNDS)},
                "rain_rate": rain / duration,
                "rain_mm": number(fc.get("precip_mm"), 0, 2000) if np.isfinite(duration)
                           and np.isfinite(rain) else np.nan,
                "snow": fc.get("snow_mask") if isinstance(fc.get("snow_mask"), bool) else None,
                "published": number(fc.get("fire_danger"), 0, 4) if fc.get("fire_danger") in range(5) else np.nan,
            })
    return rows


def features(frame, stations):
    """Trend features only connect contiguous hours of the same station and cycle."""
    x = frame[[*FIELDS, "lead", "rain_rate", "rain_mm"]].copy()
    x["hour"] = frame.valid.dt.hour
    x["cycle_hour"] = frame.cycle.dt.hour
    x["equilibrium"] = equilibrium(x.temp_c, x.rh)
    x["moisture_gap"] = x.fuel_moisture - x.equilibrium
    ordered = frame.sort_values(["station_id", "cycle", "valid"])
    changes = ordered.groupby(["station_id", "cycle"])[["lead", *FIELDS]].diff()
    for name in FIELDS:
        x[f"change_{name}"] = changes[name].where(changes.lead == 1)
    # One-hot station identity learns site exposure without a numeric ordering.
    for station in stations:
        x[f"station_{station}"] = (frame.station_id == station).astype(float)
    return x.astype("float32")


def rule_digest(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def categories(values, categorize, thresholds):
    return categorize(values[..., 3], values[..., 1], values[..., 2] * MPS_TO_KNOTS, thresholds)


def corrected(base, residual, weights):
    return np.clip(base + residual * weights, *BOUNDS.T)


def direct_tiers(frame, baseline, tier):
    """Highest same-hour signal before scenario screening, with hard snow suppression."""
    published = frame.published.fillna(0).to_numpy(int)
    direct = np.maximum(np.maximum(baseline, tier), published)
    return np.where(frame.snow.eq(True), 0, direct)


def scenario_support(frame, errors, categorize, thresholds):
    """Stress the archived weather with intact, median-centered forecast error vectors.

    The fraction crossing each threshold measures sensitivity, not probability.
    No marginal quantile mixing, gust substitution or pooling of forecast hours.
    """
    values = frame[list(DANGER_FIELDS)].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("incomplete fire weather inputs")
    support = np.zeros((len(values), 3))
    step = max(1, 250_000 // len(errors))
    for start in range(0, len(values), step):
        block = slice(start, start + step)
        fm, rh, wind = (values[block, None, :] + errors).transpose(2, 0, 1)
        tiers = categorize(fm.clip(0, 60), rh.clip(0, 100), wind.clip(0, 60) * MPS_TO_KNOTS, thresholds)
        for j, level in enumerate(HIGH_TIERS):
            support[block, j] = (tiers >= level).mean(axis=1)
    support[frame.snow.eq(True).to_numpy()] = 0.
    return support


def detect(frame, baseline, tier, model, *, center=None):
    """Keep direct evidence even when the new sensitivity check is unavailable."""
    direct = direct_tiers(frame, baseline, tier)
    if model.meta.get("detector") is None:
        return direct, direct.copy(), None
    support = scenario_support(frame, model.dry_errors, model.categorize, model.thresholds)
    scenario = np.where(support >= model.cutoffs, HIGH_TIERS, 0).max(axis=1)
    review = np.maximum(direct, scenario)
    if getattr(model, "risk_models", None):
        scores = risk_scores(frame, model.risk_models)
        analogs = historical_analog_support(frame, center, model) if getattr(model, "risk_tree", None) is not None else None
        review = learned_review(direct, review, scores, model.risk_cutoffs, analogs, getattr(model, "risk_analog_cutoffs", None))
        review[frame.snow.eq(True).to_numpy()] = 0
    return direct, review, support


def risk_features(frame):
    """Portable forecast-only features shared by modern and historical archives."""
    values = frame[[*FIELDS, "lead", "rain_rate", "rain_mm"]].copy()
    values["emc"] = equilibrium(frame.temp_c, frame.rh)
    values["moisture_gap"] = frame.fuel_moisture - values.emc
    hour = frame.valid.dt.hour
    season = frame.valid.dt.dayofyear
    values["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    values["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    values["season_sin"] = np.sin(2 * np.pi * season / 365.25)
    values["season_cos"] = np.cos(2 * np.pi * season / 365.25)
    return values.astype("float32")


def historical_moisture_features(frame):
    """The raw HRRR reconstruction requires a timestamped initial moisture state."""
    values = risk_features(frame)
    values["initial_fm10_pct"] = frame.initial_fm10_pct
    values["initial_age_hours"] = (frame.cycle - frame.initial_observed_at).dt.total_seconds() / 3600
    values["initial_temp_c"] = frame.initial_temp_c
    values["initial_rh_pct"] = frame.initial_rh_pct
    values["rain_unknown"] = frame.rain_unknown.astype(float)
    return values.astype("float32")


def risk_scores(frame, models):
    matrix = risk_features(frame)
    scores = np.column_stack([m.predict_proba(matrix)[:, 1] for m in models])
    # Critical implies Elevated. These are classifier scores, not calibrated probabilities.
    scores[:, 0] = np.maximum(scores[:, 0], scores[:, 1])
    return scores


def learned_review(direct, previous, scores, cutoffs, analogs=None, analog_cutoffs=None):
    """Retain direct evidence and combine classifier and historical analog review."""
    levels = np.maximum(direct, np.where(previous >= (4 if analogs is not None else 3), previous, 0))
    levels = np.maximum(levels, np.where(scores[:, 0] >= cutoffs[0], 2, 0))
    levels = np.maximum(levels, np.where(scores[:, 1] >= cutoffs[1], 3, 0))
    if analogs is not None:
        levels = np.maximum(levels, np.where(analogs >= analog_cutoffs, HIGH_TIERS, 0).max(axis=1))
    return levels


def historical_analog_support(frame, center, model):
    """Propagate full calibration error vectors through raw and corrected forecasts."""
    base = frame[list(FIELDS)].to_numpy(float)
    alternatives = (base,) if center is None else (base, np.asarray(center, float))
    result = np.zeros((len(frame), 3))
    for start in range(0, len(frame), 512):
        sel = slice(start, start + 512)
        for values in alternatives:
            coords = analog_coordinates(values[sel], frame.lead.to_numpy()[sel])
            _, indices = model.risk_tree.query(coords, k=NEIGHBORS)
            draws = np.clip(values[sel, None, :] + model.risk_errors[indices], *BOUNDS.T)
            tiers = categories(draws, model.categorize, model.thresholds)
            support = np.column_stack([(tiers >= k).mean(axis=1) for k in HIGH_TIERS])
            result[sel] = np.maximum(result[sel], support)
    result[frame.snow.eq(True).to_numpy()] = 0
    return result


def priority_mask(direct, review, tier, probs):
    """Prioritize direct severe signals and corroborated Elevated reviews.

    No analog requirement for corrected Elevated or direct Critical/Extreme.
    Additional Elevated candidates need support from at least 20 of 200 analogs.
    """
    return (review >= 2) & ((direct >= 3) | (tier >= 2) | (probs[:, 1] >= PRIORITY_SUPPORT))


def analog_coordinates(values, lead):
    # Scale by weather units so that humidity in percent cannot dominate wind in m/s.
    return np.column_stack((values, lead)) / [15., 15., 2., 5., 8.]


class StationMOS:
    """Load native trees and resample simultaneous errors from a separate period."""

    def __init__(self, directory, spec, categorize):
        self.root = directory if isinstance(directory, Mapping) else Path(directory)
        self.meta = json.loads(self.model_path("bundle.json").read_text())
        if (self.meta["schema"] != SCHEMA or self.meta["shadow_only"] is not True
                or self.meta["rule_digest"] != rule_digest(spec) or self.meta["fields"] != list(FIELDS)):
            raise ValueError("station model or fire rule mismatch")
        self.categorize = categorize
        self.thresholds = spec["thresholds"]
        self.stations = self.meta["stations"]
        self.weights = np.array(self.meta["weights"], float)
        if self.weights.shape != (4,) or not ((self.weights >= 0) & (self.weights <= 1)).all():
            raise ValueError("invalid station model correction weights")
        assets = ["calibration.npz", *(f"{key}.json" for key in FIELDS)]
        detector = self.meta.get("detector")
        if detector is not None:
            if detector != DETECTOR:
                raise ValueError("unknown fire weather detector")
            assets.append("detection.npz")
        self.risk_models = None
        self.risk_tree = None
        if self.meta.get("risk_schema") is not None:
            if self.meta["risk_schema"] != RISK_SCHEMA or detector != DETECTOR:
                raise ValueError("unknown historical risk model")
            assets.extend(["risk_elevated.json", "risk_critical.json", "historical_moisture.json"])
        if self.meta.get("risk_analog_cutoffs") is not None:
            assets.extend(["historical_weather_temp_c.json", "historical_weather_rh.json",
                           "historical_weather_wind_speed_ms.json", "risk_analogs.npz"])
        for name in assets:
            if sha256(self.model_path(name)) != self.meta["checksums"].get(name):
                raise ValueError(f"station model checksum mismatch for {name}")
        if self.meta.get("risk_schema") == RISK_SCHEMA:
            self.risk_cutoffs = np.asarray(self.meta["risk_cutoffs"], float)
            if self.risk_cutoffs.shape != (2,) or not ((self.risk_cutoffs > 0) & (self.risk_cutoffs <= 1)).all():
                raise ValueError("invalid classifier cutoffs")
            self.risk_models = []
            for name in ("risk_elevated.json", "risk_critical.json"):
                classifier = xgb.XGBClassifier(n_jobs=2)
                classifier.load_model(self.model_path(name))
                self.risk_models.append(classifier)
        if self.meta.get("risk_analog_cutoffs") is not None:
            self.risk_analog_cutoffs = np.asarray(self.meta["risk_analog_cutoffs"], float)
            if self.risk_analog_cutoffs.shape != (3,) or not ((self.risk_analog_cutoffs > 0) & (self.risk_analog_cutoffs <= 1)).all():
                raise ValueError("invalid historical analog thresholds")
            with np.load(self.model_path("risk_analogs.npz"), allow_pickle=False) as bank:
                self.risk_tree = cKDTree(bank["coords"])
                self.risk_errors = bank["errors"]
            if (self.risk_tree.n < NEIGHBORS or self.risk_tree.m != 5
                    or self.risk_errors.shape != (self.risk_tree.n, 4) or not np.isfinite(self.risk_errors).all()):
                raise ValueError("invalid historical error bank")
        if detector is not None:
            with np.load(self.model_path("detection.npz"), allow_pickle=False) as data:
                self.dry_errors, self.cutoffs = data["errors"], data["cutoffs"]
            if (self.dry_errors.ndim != 2 or self.dry_errors.shape[1] != 3 or len(self.dry_errors) < 200
                    or not np.isfinite(self.dry_errors).all() or self.cutoffs.shape != (3,)
                    or not ((self.cutoffs > 0) & (self.cutoffs <= 1)).all()):
                raise ValueError("invalid fire weather detector")
        self.models = []
        for name in FIELDS:
            model = xgb.XGBRegressor(n_jobs=2)
            model.load_model(self.model_path(f"{name}.json"))
            self.models.append(model)
        with np.load(self.model_path("calibration.npz"), allow_pickle=False) as bank:
            self.tree = cKDTree(bank["coords"])
            self.errors = bank["errors"]
        if (self.tree.n < NEIGHBORS or self.tree.m != 5 or self.errors.shape != (self.tree.n, 4)
                or not np.isfinite(self.errors).all()):
            raise ValueError("invalid station calibration sample")

    def model_path(self, filename):
        return Path(self.root[filename]) if isinstance(self.root, Mapping) else self.root / filename

    def predict_historical(self, frame):
        """Predict raw-HRRR weather and moisture for a reconstructed forecast trajectory."""
        if self.meta.get("historical_weather_weights") is None:
            raise ValueError("historical reconstruction model unavailable")
        age = (frame.cycle - frame.initial_observed_at).dt.total_seconds() / 3600
        if (frame.initial_fm10_pct.notna() & (~age.between(0, 3))).any():
            raise ValueError("historical moisture observation outside the causal initialization window")
        center = frame[list(FIELDS)].to_numpy(float).copy()
        if not np.isfinite(center).all():
            raise ValueError("incomplete historical forecast")
        weather = risk_features(frame)
        moisture = historical_moisture_features(frame)
        if list(moisture) != self.meta["historical_moisture_features"]:
            raise ValueError("historical moisture feature mismatch")
        for i, name in enumerate(FIELDS):
            filename = f"historical_weather_{name}.json" if i < 3 else "historical_moisture.json"
            fitted = xgb.XGBRegressor(n_jobs=2)
            fitted.load_model(self.model_path(filename))
            weight = self.meta["historical_weather_weights"][name] if i < 3 else self.meta["historical_moisture"]
            center[:, i] = np.clip(center[:, i] + weight*fitted.predict(weather if i < 3 else moisture), *BOUNDS[i])
        return center

    def predict(self, frame, *, selected=None):
        if not frame.station_id.isin(self.stations).all():
            raise ValueError("station outside the fitted network")
        # Construct trends before selecting rows with observations for scoring.
        x = features(frame, self.stations)
        if selected is not None:
            frame, x = frame.loc[selected], x.loc[selected]
        if frame.empty:
            raise ValueError("no station forecast hours")
        base = frame[list(FIELDS)].to_numpy(float)
        if not np.isfinite(base).all():
            raise ValueError("incomplete station weather")
        if list(x) != self.meta["features"]:
            raise ValueError("station predictor mismatch")
        residual = np.column_stack([m.predict(x) for m in self.models])
        center = corrected(base, residual, self.weights)
        # Each analog supplies all four errors together, preserving their dependence.
        # Chunking keeps statewide historical replays bounded in memory.
        results = []
        for start in range(0, len(frame), 512):
            sel = slice(start, start + 512)
            coords = analog_coordinates(center[sel], frame.lead.to_numpy()[sel])
            _, indices = self.tree.query(coords, k=NEIGHBORS)
            draws = np.clip(center[sel, None, :] + self.errors[indices], *BOUNDS.T)
            tiers = categories(draws, self.categorize, self.thresholds)
            probs = np.column_stack([(tiers >= k).mean(axis=1) for k in range(1, 5)])
            low, high = np.quantile(draws, [.1, .9], axis=1)
            results.append((low, high, probs))
        low, high, probs = (np.concatenate(parts) for parts in zip(*results))
        tier = categories(center, self.categorize, self.thresholds)
        snow = frame.snow.eq(True).to_numpy()
        tier[snow], probs[snow] = 0, 0.
        return center, low, high, tier, probs
