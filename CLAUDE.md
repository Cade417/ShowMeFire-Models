# ShowMeFire-Models

Model training for Show Me Fire. It runs on a different machine from the server (one with more storage or a GPU) and is not deployed.

- Set `SMF_DATA_ROOT` to where the training data lives; it defaults to the git-ignored `data/` folder (see `paths.py`). Bulk data is never pushed to this repo.
- Training input comes from the daily archive ZIPs the API builds (`api/services/archive_bundler.py`), unpacked with `pipelines/unpack_archive_zip.py`.
- Legacy XGBoost pipeline order: `ingest_obs.py`, `index_stations.py`, `create_snapshots.py` / `extract_hrrr.py`, `generate_training_set.py`, `prepare_features.py`, `train_model.py` (all in `pipelines/`).
- The RTMA/HRRR spatial model follows `docs/spatial_fuel_moisture_runbook.md`, not the legacy commands above; its workflow differs.
- Terrain, land-cover and fuel rasters are acquired and bundled only here, because the production API imports the published bundle and never rebuilds geography.
- Models reach production only as a GitHub release made with `pipelines/publish_release.py`, which the API imports as a beta. This repo's `models/versioning.py` is its own copy of the API's registry; the two never share files.
