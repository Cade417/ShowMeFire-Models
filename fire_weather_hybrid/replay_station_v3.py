"""Replay the fitted historical V3 model on its reserved forecast cases."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from risk_fusion.rule_uncertainty import category_vectorized
from spatial.rule_contract import CATEGORY_LABELS, RULE_SPEC
from .station_mos import FIELDS, StationMOS, categories, historical_analog_support, learned_review, risk_scores
from .train_station_v3 import history_frame, prior_predictions


def replay(historical, candidate, previous, output):
    model = StationMOS(candidate, RULE_SPEC, category_vectorized)
    v2 = StationMOS(previous, RULE_SPEC, category_vectorized)
    frame = history_frame(pd.read_parquet(historical))
    recorded = pd.read_parquet(candidate / "historical-moisture-forecasts.parquet")
    split = recorded.set_index(["station_id", "cycle", "valid"]).v3_split
    frame["split"] = pd.MultiIndex.from_frame(frame[["station_id", "cycle", "valid"]]).map(split)
    results = []
    for part in ("frozen", "challenge"):
        data = frame[frame.split == part]
        center = model.predict_historical(data)
        expected = recorded.set_index(["station_id", "cycle", "valid"]).v3_fm10_pct.reindex(
            pd.MultiIndex.from_frame(data[["station_id", "cycle", "valid"]])).to_numpy()
        np.testing.assert_allclose(center[:, 3], expected, atol=1e-5)
        _, _, _, direct, old_review = prior_predictions(data, frame, v2)
        tier = categories(center, category_vectorized, RULE_SPEC["thresholds"])
        score = risk_scores(data, model.risk_models)
        analog = historical_analog_support(data, center, model)
        review = learned_review(np.maximum(direct, tier), old_review, score, model.risk_cutoffs,
                                 analog, model.risk_analog_cutoffs)
        result = data[["station_id", "cycle", "valid", "split", "selection", "observed_at", "obs_temp",
                       "obs_rh", "obs_wind", "obs_fm", "category", "initial_fm10_pct", "rain_mm", "rain_unknown"]].copy()
        for i, name in enumerate(FIELDS):
            result[f"baseline_{name}"] = data[name]
            result[f"v3_{name}"] = center[:, i]
        result["v2_review"] = [CATEGORY_LABELS[max(0, k)] for k in old_review]
        result["v3_category"] = [CATEGORY_LABELS[k] for k in tier]
        result["v3_review"] = [CATEGORY_LABELS[k] for k in review]
        for i, label in enumerate(CATEGORY_LABELS[2:]):
            result[f"analog_{label.lower()}"] = analog[:, i]
            if i < 2:
                result[f"classifier_{label.lower()}"] = score[:, i]
        results.append(result)
    result = pd.concat(results, ignore_index=True)
    output.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output / "historical-forecast-replay.parquet", index=False)
    result[result.split == "challenge"].to_csv(output / "march-14-2025-challenge.csv", index=False)
    print(f"Verified {len(result):,} frozen and challenge forecast rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    replay(args.historical, args.candidate, args.previous, args.output)
