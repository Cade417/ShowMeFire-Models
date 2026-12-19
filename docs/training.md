# Training a model

```powershell
.\smf list                       # every model and its stages
.\smf run fuel_moisture          # gate -> retrain -> compare with the live model
.\smf run fuel_moisture --stage evaluate
.\smf dashboard                  # guided "Train a model" page, http://127.0.0.1:8787
```

Stages: `data`, `build`, `train`, `evaluate`, `register`. The data gate (see [data.md](data.md)) runs before the first three.

## Judging a candidate

The point of training is not a good number but a better model than the one running. `pipeline/headtohead.py` holds the rules every
family shares. Both models score the **same rows**; only rows the live model had not seen count when its training end is known; the
candidate must have at least 5% lower MAE, survive resampling whole days, be no worse on the critical subset (for fuel moisture, dry fuels,
chosen by the live model's prediction), and have no larger bias. At least 500 rows over 30 days are required.

Only `fuel_moisture` has an adapter (`pipelines/compare_fuel_moisture.py`). To add a family: write `<family>_head_to_head.json` from its
evaluate step via `headtohead.judge(...)` including `candidate.sha256`, then add the family to `FAMILIES` in `pipeline/headtohead.py`.
From then on `smf release` refuses that family without matching evidence.

## Which model is live

The server writes `live.json` (identity, checksum, version) on a fixed GitHub release named `registry` whenever it promotes or rolls
back, and marks the live release as a normal release. The compare step reads it; no SSH needed.

## Your own model

`.\smf new-model grass_fire_risk --target risk` scaffolds `custom_models/<name>/` from a CSV with no code.
