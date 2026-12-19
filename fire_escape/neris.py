"""Independent test: score a trained bundle on fire-department (NERIS) vegetation fires it never saw.

    python -m fire_escape.neris [--bundle DIR ...]

The NERIS export holds Missouri outdoor-fire incidents from mid 2025 on: a different reporting system,
different years and a different mix of fires (every fire-department run, most of them tiny) from the
FPA-FOD record the model was fitted to. Nothing here is used for training.

Outcomes, from strongest to weakest evidence that a fire got away:
- acres_10 / acres_40: reported burned area, where the department filled it in (about a quarter do).
- multi_agency: mutual aid was received, or more than one department reported the same fire.
- units_5: five or more units responded in total.
- long_2h: the incident lasted two hours or more.
The last three are proxies for size, not size.

Time: `call_create` is used only for the calendar date, read as its own clock date. (Calls peak at 14-15 h
on that clock, the afternoon, so it is local time whatever its label says.) One fire reported by several
departments is collapsed to one row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from fire_escape import build_dataset as bd
from fire_escape import predict

VEGETATION_TYPES = ("VEGETATION_GRASS_FIRE", "WILDFIRE_WILDLAND", "WILDFIRE_URBAN_INTERFACE")
MO_BBOX = (-95.9, 35.9, -88.9, 40.7)
OUTCOMES = ("acres_10", "acres_40", "multi_agency", "units_5", "long_2h")
BASELINES = {"pfdi_only": "pfdi_flame_ft", "erc_only": "erc_prev", "burning_index_only": "bi"}
MIN_EVENTS = 20


def default_path() -> Path:
    return paths.FIRE_ESCAPE_SOURCE_DIR / "neris" / "neris_mo_outdoor.geojson"


def load(path: Path) -> pd.DataFrame:
    """Vegetation fires inside Missouri's bounding box, one row per department report."""
    features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
    raw = pd.DataFrame([feature["properties"] for feature in features])
    kind = raw["type_1"].astype(str).str.rsplit("||", n=1).str[-1]
    when = pd.to_datetime(raw["call_create"], unit="ms")
    frame = pd.DataFrame({
        "lat": raw["y"].astype(float), "lon": raw["x"].astype(float), "date": when.dt.normalize(), "kind": kind,
        "department": raw["department_name"], "units": raw["unit_response_count"].astype(float),
        "duration_s": raw["duration"].astype(float), "received_aid": raw["aid_direction"].isin(["RECEIVED", "BOTH"]),
        "acres": raw["acres_burned"].where(raw["acres_burned"] >= 0)})
    inside = (frame.lon.between(MO_BBOX[0], MO_BBOX[2]) & frame.lat.between(MO_BBOX[1], MO_BBOX[3])
              & frame.kind.isin(VEGETATION_TYPES))
    return frame[inside].sort_values("date").reset_index(drop=True)


def collapse(reports: pd.DataFrame, radius_km: float = bd.DEDUP_RADIUS_KM) -> pd.DataFrame:
    """One row per fire: reports of one day within `radius_km` of each other (chained) are one fire. Units
    are summed over departments; acres and duration take the largest report."""
    from scipy.spatial import cKDTree

    x = reports["lon"].to_numpy() * bd.KM_PER_DEG_LAT * np.cos(np.radians(38.3))
    y = reports["lat"].to_numpy() * bd.KM_PER_DEG_LAT
    cluster = np.arange(len(reports))
    for rows in reports.groupby("date").indices.values():
        if len(rows) < 2:
            continue
        for a, b in cKDTree(np.c_[x[rows], y[rows]]).query_pairs(radius_km):
            low, high = sorted((cluster[rows[a]], cluster[rows[b]]))
            cluster[cluster == high] = low
    grouped = reports.assign(cluster=cluster).groupby("cluster")
    fires = grouped.agg(lat=("lat", "mean"), lon=("lon", "mean"), date=("date", "first"), units=("units", "sum"),
                        duration_s=("duration_s", "max"), received_aid=("received_aid", "any"), acres=("acres", "max"),
                        departments=("department", "nunique"),
                        wildland=("kind", lambda kinds: bool((kinds != "VEGETATION_GRASS_FIRE").any()))).reset_index(drop=True)
    fires["doy"] = fires["date"].dt.dayofyear
    fires["year"], fires["month"] = fires["date"].dt.year, fires["date"].dt.month
    return fires


def outcomes(fires: pd.DataFrame) -> pd.DataFrame:
    """Float 0/1 columns; NaN where the outcome is unknown (acres not reported)."""
    known = fires["acres"].notna()
    return pd.DataFrame({
        "acres_10": np.where(known, fires["acres"] >= 10, np.nan), "acres_40": np.where(known, fires["acres"] >= 40, np.nan),
        "multi_agency": (fires["received_aid"] | (fires["departments"] > 1)).astype(float),
        "units_5": (fires["units"] >= 5).astype(float), "long_2h": (fires["duration_s"] >= 7200).astype(float)},
        index=fires.index)


def auc(label, score) -> dict:
    """AUC over the rows where both are known, with a bootstrap 90 % interval; None with too few events."""
    label, score = np.asarray(label, dtype=float), np.asarray(score, dtype=float)
    ok = np.isfinite(label) & np.isfinite(score)
    label, score = label[ok], score[ok]
    events = int(label.sum())
    out = {"n": int(label.size), "events": events, "auc": None}
    if events >= MIN_EVENTS and events < label.size:
        rng = np.random.default_rng(811)
        draws = []
        for _ in range(300):
            pick = rng.integers(0, label.size, label.size)
            if 0 < label[pick].sum() < label.size:
                draws.append(roc_auc_score(label[pick], score[pick]))
        out.update({"auc": round(float(roc_auc_score(label, score)), 3),
                    "auc_90": [round(float(np.quantile(draws, 0.05)), 3), round(float(np.quantile(draws, 0.95)), 3)]})
    return out


def evaluate(frame: pd.DataFrame, bundles: dict[str, dict]) -> dict:
    """AUC of each bundle's two outputs, and of the one-index baselines, against each outcome: on every fire,
    and on fires outside built-up areas (less than 30 % nonburnable within 1 km), where the question matters."""
    truth = outcomes(frame)
    scores = {f"{name}:{target}": values for name, bundle in bundles.items()
              for target, values in predict.predict(bundle, frame).items()}
    scores.update({name: frame[column].to_numpy() for name, column in BASELINES.items()})
    subsets = {"all": np.ones(len(frame), dtype=bool), "outside_built_up": (frame["frac_nonburnable"] < 0.3).to_numpy()}
    report = {"fires": int(len(frame)), "dates": [str(frame.date.min().date()), str(frame.date.max().date())],
              "acres_reported": int(frame.acres.notna().sum()), "subsets": {}}
    for subset, mask in subsets.items():
        report["subsets"][subset] = {outcome: {name: auc(truth[outcome][mask], values[mask]) for name, values in scores.items()}
                                     for outcome in OUTCOMES}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--neris", type=Path, default=default_path())
    parser.add_argument("--bundle", type=Path, action="append", help="bundle directory; repeat to compare")
    parser.add_argument("--report", type=Path, default=paths.REPORTS_DIR / "fire_escape_neris_test.json")
    args = parser.parse_args()
    reports = load(args.neris)
    fires = collapse(reports)
    frame, summary = bd.featurize(fires, paths.FIRE_ESCAPE_GRIDMET_DIR, paths.STATIC_SOURCE_DIR, bd.station_daily())
    bundles = {path.name: predict.load_bundle(path) for path in (args.bundle or [paths.FIRE_ESCAPE_CANDIDATE_DIR])}
    report = {"reports": int(len(reports)), **summary, **evaluate(frame, bundles)}
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({key: report[key] for key in ("reports", "fires", "dates", "acres_reported", "with_airport_wind")})
    for subset, body in report["subsets"].items():
        print(subset)
        for outcome, rows in body.items():
            first = next(iter(rows.values()))
            print(f"  {outcome:13} n={first['n']:5} events={first['events']:4}  " +
                  "  ".join(f"{name.replace('fire_escape_candidate', 'cand')}={row['auc']}" for name, row in rows.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
