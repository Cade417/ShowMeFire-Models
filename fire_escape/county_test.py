"""Independent test of the county-day model on fire-department (NERIS) records from 2026.

    python -m fire_escape.county_test

For each county and day the model gives the chance that a fire of 10 (100) acres or more is reported. NERIS
says what the fire departments actually ran that day. Not every department reports to NERIS and reporting
ramped up through late 2025, so the test keeps only the window FIRST_DAY..LAST_DAY and the counties with at
least MIN_COUNTY_FIRES vegetation fires in it; a silent county is unknown, not quiet.

Outcomes per county-day: a vegetation fire reported at 10 acres or more (an undercount: most departments
leave acres blank), a fire that drew more than one agency, a fire that ran two hours or more, and a busy
day (BUSY_FIRES or more vegetation fires).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import paths
from fire_escape import neris, predict

FIRST_DAY, LAST_DAY = "2026-01-01", "2026-08-27"
MIN_COUNTY_FIRES = 20
BUSY_FIRES = 3
OUTCOMES = ("neris_acres_10", "neris_multi_agency", "neris_long_2h", "busy_day", "any_fire")
BASELINES = {"pfdi_only": "pfdi_peak_flame_ft", "erc_only": "erc_prev", "burning_index_only": "bi"}


def reporting_window(panel: pd.DataFrame) -> pd.DataFrame:
    window = panel[(panel.date >= FIRST_DAY) & (panel.date <= LAST_DAY)]
    per_county = window.groupby("fips")["neris_fires"].sum()
    return window[window.fips.isin(per_county[per_county >= MIN_COUNTY_FIRES].index)].reset_index(drop=True)


def evaluate(panel: pd.DataFrame, bundle: dict) -> dict:
    window = reporting_window(panel)
    truth = window.assign(busy_day=(window.neris_fires >= BUSY_FIRES).astype(float), any_fire=(window.neris_fires > 0).astype(float))
    scores = {f"model:{target}": values for target, values in predict.predict(bundle, window).items()}
    scores.update({name: window[column].to_numpy() for name, column in BASELINES.items()})
    report = {"window": [FIRST_DAY, LAST_DAY], "counties": int(window.fips.nunique()), "county_days": int(len(window)), "outcomes": {}}
    for outcome in OUTCOMES:
        report["outcomes"][outcome] = {name: neris.auc(truth[outcome], values) for name, values in scores.items()}
    # What a duty officer would feel: how the observed rate climbs with the forecast.
    probability = scores["model:escape_10ac"]
    order = np.argsort(probability)
    report["rate_by_forecast_fifth"] = [
        {"forecast_10ac": round(float(probability[chunk].mean()), 4),
         **{outcome: round(float(truth[outcome].to_numpy()[chunk].mean()), 4) for outcome in OUTCOMES}}
        for chunk in np.array_split(order, 5)]
    top = probability >= np.quantile(probability, 0.9)
    report["top_tenth_of_days_capture"] = {outcome: round(float(truth[outcome].to_numpy()[top].sum() / max(truth[outcome].sum(), 1)), 3)
                                           for outcome in OUTCOMES}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bundle", type=Path, default=paths.FIRE_ESCAPE_COUNTY_CANDIDATE_DIR)
    parser.add_argument("--report", type=Path, default=paths.REPORTS_DIR / "fire_escape_county_neris_test.json")
    args = parser.parse_args()
    report = evaluate(pd.read_parquet(paths.FIRE_ESCAPE_COUNTY_NERIS), predict.load_bundle(args.bundle))
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({key: report[key] for key in ("window", "counties", "county_days")})
    for outcome, rows in report["outcomes"].items():
        first = next(iter(rows.values()))
        print(f"  {outcome:19} events={first['events']:5}  " + "  ".join(f"{name}={row['auc']} {row.get('auc_90', '')}" for name, row in rows.items()))
    print("  observed rate by forecast fifth:", report["rate_by_forecast_fifth"])
    print("  top tenth of county-days captures:", report["top_tenth_of_days_capture"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
