# Pipeline + dashboard

A local web dashboard over the existing data-acquisition and training
scripts. Nothing here replaces any puller or training script - it's a thin
layer that (1) dedupes the sequencing/status-reporting logic that used to
be copy-pasted between `scripts/sync_training_data.py` and
`scripts/acquire_training_data.py`, and (2) puts a browser UI on top so you
can see freshness/registry state and trigger runs without remembering which
script takes which flags.

## Running it

```
pip install -r requirements.txt -r requirements-dashboard.txt
python -m dashboard.app
```

Opens on `http://127.0.0.1:8787`, bound to localhost only. (`SMF_DASHBOARD_PORT` picks another port, so a second copy
can run beside one that is already open.) The data folder it reads, and its free space, are shown top right.

## The "Train a model" page (start here)

The dashboard opens on a guided page. Five steps, top to bottom:

1. **Pick a model.** One card per model: what it does in a sentence, its registered version, and how its last
   test went (passed / failed / no test yet). The filter box and **+ New model** are above the cards.
2. **Is it ready?** A checklist run before anything starts (`pipeline/guide.py: readiness`): the scripts exist, disk
   space, settings the chain needs (e.g. `SMF_LFPS_EMAIL`), input files nothing in the chain creates, how old the
   newest downloaded data is, and whether this model (or another) is already training. Red blocks the Start
   button; yellow only warns. A yellow data-age warning has a button that runs the no-network restore.
3. **What do you want to run?** Everything / only re-run the test / retrain skipping data and table building / pick
   up where the last run failed. (Models that are one script have only "everything".)
4. **Progress.** A live step list (done / running / failed / not run), elapsed time, Cancel, and the raw log folded away.
5. **Result.** The scorecard in plain words: passed or failed, how much better than the best simple baseline,
   which checks failed, how the headline moved since the previous run, and what is registered now.

Nothing on this page publishes or releases anything. A passing run only produces a candidate.

### Your own model, no code (`smf new-model` / **+ New model**)

```
.\smf new-model grass_fire_risk --label "Grass fire risk" --kind regression --target spread_rate
```

This creates `custom_models/grass_fire_risk/` (a `config.json`, four small wrapper files and a README) and
registers it, so it shows up in the dashboard, `smf list`, `smf run` and `smf report` like any other model.
You supply one table at `<SMF_DATA_ROOT>/custom/grass_fire_risk/dataset.csv`: a column to predict, a `date`
column, and numeric feature columns. The shared engine (`custom_models/runtime.py`) then:

- **build** - splits by time (the newest 20% of dates are the test set; a date is never split in half) and flags any
  column that nearly equals the answer;
- **train** - fits XGBoost on the older rows only;
- **evaluate** - scores the newer rows against "just guess the average"; the model must beat it by 5%, have enough
  rows, use a time-ordered split and have no leaking column, or the report fails;
- **register** - only after a passing report, marks the candidate ready under `custom/<name>/candidate/`. It never
  touches `models/config.json` and never goes live.

Edit a model's `config.json` for the target column, columns to ignore, test fraction and XGBoost settings; edit its
wrapper files for anything the engine does not do. Registry entries live in `custom_models/targets.json`.

## What the Overview tab shows

- **Data sources** - one row per puller (R2 mirror restore, Synoptic, HRRR,
  day-archive restore, RTMA, RRFS, archive-zip rsync), with complete/pending/failed
  counts and the latest captured day/cycle, read straight from each
  puller's own manifest. "Sync" launches that puller's own CLI as a
  background job - it does exactly what running the script yourself would
  do.

### R2 mirror restore (no network)

`scripts/migration/` already pulled the *entire* R2 archive bucket down to
local disk once (see its own README) - that's a full mirror of the bucket's
key layout at `<SMF_DATA_ROOT>/r2_pull/data-v2/objects/<date>/<source>/
<sha256>/<name>`, going back further than most of the live pullers' own
retention (e.g. RRFS source windows are short-lived upstream).
`pipeline/r2_restore.py` is the step that actually makes that data usable:
it copies anything still missing from that local mirror into the real
working cache dirs (`cache/hrrr`, `cache/rrfs`, `archive/raw_data`) under
the exact filenames the backfill scripts look for, verifying each file's
embedded sha256 as it goes. Zero network calls, zero R2 credentials needed
- this only reorganizes files already on disk. It runs first in the
sequence (`pipeline/registry.py`'s `SEQUENCED_STEPS`), so Synoptic/HRRR/RRFS
have less left to actually fetch from the internet afterward.

This only covers `hrrr`, `rrfs`, and `observations` (Synoptic raw_data) -
the three sources `api/services/archive_store.py` actually archives to R2.
RTMA is not in that older archive; it comes from the nightly day-archive bundles (`pipeline/day_restore.py`).
FV3-HIRES was retired (NOAA no longer serves it) and is no longer a data source.
- **Models** - one row per entry in `models/model_types.py::KNOWN_MODEL_TYPES`
  plus the detection-confidence model (see below), showing the current
  stable/beta version and performance metric from `models/config.json` and
  a training-run count from `reports/experiments/<model_type>.jsonl`.
  "Train" is only enabled for model types with a single-command retrain
  wired up in `pipeline/registry.py`'s `TRAIN_TARGETS`.
  The **Scorecard** column is the model's latest evaluation in the common
  format (`smf report`, see `smf/report.py`): its verdict, and its headline
  number beside the best baseline scored on the same rows.
- **Job log** - every job, whether it was started from the dashboard or from
  a terminal (`smf run ...`), with its command and tailed stdout/stderr, and
  a **Cancel job** button that stops the job and everything it started. Jobs
  live as files under `SMF_DATA_ROOT/reports/jobs/` (`<id>.json`, `.log`,
  `.exit`; see `pipeline/jobs.py`), so they are still listed, with their true
  final state, after the dashboard restarts. A second job for the same model
  or data source is refused while the first is running.

## CLI equivalents

Nothing moved - the same commands as before still work:

```
python -m pipeline.run --status
python -m pipeline.run --dry-run
python scripts/sync_training_data.py
python scripts/acquire_training_data.py
```

`pipeline/run.py` is now the one place sequencing/status logic lives;
both of the above scripts call into it.

## Adding a new data source

Add one `DataSource(...)` entry to `pipeline/registry.py`'s `DATA_SOURCES`
list: key, label, the puller script's path, its manifest path, and the
manifest's top-level dict key (`"days"` / `"runs"` / `"analyses"` /
`"cycles"`, whatever that puller uses). If the new puller's window is
derived from another source instead of a standalone `--days-back` (like
RTMA depends on HRRR), don't add its key to `STEPS_SUPPORTING_DAYS_BACK`.

## Adding a new trainable model

Add one `TrainTarget(...)` entry to `pipeline/registry.py`'s
`TRAIN_TARGETS` list: `model_type` (must match a `KNOWN_MODEL_TYPES` entry),
a label, and either `script=` (a single Python script with a CLI) or
`module=` (for a `python -m package.module` style entrypoint, e.g.
`ensemble_fire_danger.retrain`).

### Multi-step families

Families that are a chain of scripts (the station-sequence, hybrid V3, V4,
V5 and fire-behavior pipelines) use `steps=[TrainStep(...), ...]` instead of
`script=`. The target still runs as one dashboard job:
`python -m pipeline.train_steps <model_type>` runs the steps in order and
stops at the first failure, printing the step number to resume from:

```bash
python -m pipeline.train_steps fuel_moisture_station_hybrid --list          # show the steps, run nothing
python -m pipeline.train_steps fuel_moisture_station_hybrid                 # run all
python -m pipeline.train_steps fuel_moisture_station_hybrid --from-step 3   # resume after a failure
```

Step args may use `{env:NAME}` (a value you must set in the environment or
`.env`; checked before any step runs) and `{latest:REL_GLOB}` (the newest file
matching the glob under `SMF_DATA_ROOT`, resolved just before the step runs -
used to hand a freshly tuned checkpoint to the evaluate/register steps).

Two things are deliberately not one-click:

- **`fuel_moisture_spatial`**: `spatial/run_ablation.py` calls
  `train_spatial._gate()`, which reads `reports/sequence_metrics.json`. Nothing
  in the repo writes that file, so the step can't pass without `--force`, which
  the runbook forbids for a registrable candidate. Run its steps by hand until
  that gate is reconciled with `evaluate_station_candidate.py`'s outputs.
- **V4 local registration**: needs 30+ days of prospective evidence, so the V4
  target stops at the shadow export.

## Detection-confidence model (sibling `api/` repo)

`api/detection-confidence-model/retrain.py` lives in the separate `api/`
checkout, not here. Set `SMF_API_REPO_ROOT` in `.env` to that repo's path
(see `.env.example`) and the dashboard will pick it up automatically; leave
it unset if you don't have that repo checked out on this machine.
