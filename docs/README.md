# Model training: where everything is

The three current guides: [data.md](data.md), [training.md](training.md), [release.md](release.md). The other files here are older plans and runbooks and may be out of date.

Start here. One command runs everything in this repo:

```powershell
.\smf list                              # every model: its stages, report and release path
.\smf status                            # data freshness and registered versions
.\smf doctor                            # is this machine set up?
.\smf data pull                         # run the data pullers (or name some: .\smf data pull synoptic hrrr)
.\smf run fire_escape                   # run a model's whole chain
.\smf run fire_escape --list            # print the steps, run nothing
.\smf run fire_escape --stage evaluate  # only one stage
.\smf run fire_escape --from-stage train
.\smf mirrors check                     # the files shared with the API repo
```

`.\smf` always uses this repo's `.venv`, so it does not matter which Python is on your PATH.

## How a model is described

For the local 09Z and 12Z station forecast correction model, see [Station fire-weather guidance](station_mos.md).

Every model is one entry in [`pipeline/registry.py`](../pipeline/registry.py): its steps, each tagged with a stage.

| Stage | Meaning |
|---|---|
| `data` | download or pull what the model needs |
| `build` | turn raw data into the training table |
| `train` | fit |
| `evaluate` | score on held-out data and write the report |
| `register` | write the candidate (a registry beta, or a release folder) |

Adding a model is adding one entry there. `smf` only launches each script's own command line; it does not
re-implement any of them. `pipeline/train_steps.py` runs the steps in order and stops at the first failure,
printing the command to resume.

## Shipping a model to the server

Run `.smf release <model>` after training and reviewing the scorecard. A failing scorecard
requires `--allow-failed`. Publishing uses the configured `SMF_GITHUB_REPO` or an explicit `--repo`.

| Model | Package | Install |
|---|---|---|
| Registry beta | `.smf release <model>` | Import into the beta registry from `/admin/models` |
| Fire Escape | `.smf release fire_escape` | Enter the release tag in the Fire Escape panel on `/admin/models` |

Use `--archive-only` for a local Fire Escape ZIP and `--out <directory>` to choose its destination.
New archives include checksums for the release files and shared feature code. The API backend needs
the GitHub CLI, access to the configured repository, and write access to the same model storage used
by the worker. The panel can restore the previous release. The existing server installer can still
install older archives. Promotion is a separate action.

## Website and workstation

1. Set `SMF_MODEL_TRAINING_ENABLED=1` in the API backend and restart it.
2. Sign in to `/admin/model-training` as an owner or admin. Register the workstation and copy its token.
3. Set `SMF_RUNNER_API_URL` to the API origin and `SMF_RUNNER_TOKEN` in this repository's `.env`.
4. Start `.smf runner` on the workstation. Use `.smf runner --once` to check the connection.
   The page shows the workstation's disk space, data coverage, recent jobs, log tails and scorecards.

To run training from the website, set `SMF_MODEL_TRAINING_REMOTE=1` on the API and restart the backend.
On the workstation set `SMF_RUNNER_REMOTE=1` and `SMF_RUNNER_MODELS` to a comma-separated list of
model keys, then restart the runner. Run and Cancel require admin confirmation. Only jobs started
from the website can be cancelled there. Queued requests expire after 15 minutes. Pause remote starts on the admin page to clear the queue. Stop the runner
or clear its remote flag to disable new assignments. For a running local job, use `.smf cancel <id>`.
Training datasets stay on the workstation. Only status metadata and redacted log tails are sent to the API.

Open **Admin → System → Training Data Transfers** to queue a download and restore on a registered
workstation. Use the same API remote-start setting and set `SMF_RUNNER_REMOTE=1` and
`SMF_RUNNER_TRANSFERS=1` on that workstation. Set `SMF_DATA_ROOT` to the local training disk.
`SMF_RUNNER_MODELS` is needed only for remote training jobs.

- For R2, install `requirements-migration.txt` and configure `R2_ACCOUNT_ID`,
  `R2_ACCESS_KEY_ID`, and `R2_SECRET_ACCESS_KEY` with read access to the archive bucket.
  Match the API's bucket and `SMF_DAY_ARCHIVE_PREFIX` if it uses custom values.
- For server archives, configure `SMF_SSH_TARGET` and `SMF_REMOTE_ARCHIVE_DIR` with working
  non-interactive SSH and rsync. Server transfers fetch the selected whole-day ZIPs.

Select up to 31 days and, for R2, the training components to pull. The workstation downloads
directly, verifies R2 ZIP and member checksums, and reports restore results in the job log.
Retry the same selection to reuse verified ZIPs or resume partial transfers. The website's
training transfer does not issue R2 retention receipts. The full-bundle receipt remains in Data Archive.

## Files shared with the API repo

The two repos never import each other. Code both need is copied byte for byte and listed in the API's
`core/contract_mirrors.json`. `.\smf mirrors check` compares every pair (ignoring Windows line endings);
`.\smf mirrors sync --from training|api` copies the side you say is right and records the new checksum.

## The guides

| Guide | Use it for |
|---|---|
| [model_lifecycle.md](model_lifecycle.md) | the full capture, train, publish, import, promote reference, per model family |
| [pipeline_dashboard.md](pipeline_dashboard.md) | the local dashboard (`python -m dashboard.app`, http://127.0.0.1:8787) |
| [spatial_fuel_moisture_runbook.md](spatial_fuel_moisture_runbook.md) | the station and spatial fuel-moisture families (V3, V4, V5) |
| [ensemble_fire_danger_retraining_runbook.md](ensemble_fire_danger_retraining_runbook.md) | the ensemble fire danger retrain |
| [observed_spread_rate_runbook.md](observed_spread_rate_runbook.md) | the LANDFIRE / topography bundle for the spread-rate product |
| [detection_dataset.md](detection_dataset.md) | the detection-confidence dataset |
| `fire_escape/__init__.py` | the fire escape models (docstring) |

Plans and design notes (history, not instructions): `ml_tooling_plan.md`, `fire_weather_ml_plan.md`,
`fire_weather_hybrid_plan.md`, `retraining_and_fire_weather_risk_plan.md`, `wildland_fire_ml_confidence_plan.md`,
`vegetation_fire_target_v1.md`, `detection_confidence_decisions.md`.

## Other folders

| Folder | What it is |
|---|---|
| `pipeline/` | the registry, the step runner, data-source status (what `smf` drives) |
| `pipelines/` | the fuel-moisture retrain and the registry publish / promote scripts |
| `scripts/` | the data pullers and one-off builders |
| `dashboard/` | the local web dashboard |
| `model_lab/` | the older Streamlit lab (fuel moisture and fire danger only); frozen |
| `attic/` | scripts nothing runs any more |
