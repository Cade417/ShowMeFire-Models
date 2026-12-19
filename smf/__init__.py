"""smf: the one front door to this repo.

    smf list                      every model: its stages, report, release path
    smf status                    data freshness and registered model versions
    smf models [family]           every model version: one checksum-based name, status (local/published/live/retired), score
    smf keepup                    unpack downloaded bundles, check the data, say which models to retrain
    smf doctor                    environment check
    smf data pull [source ...]    run the data pullers (all, or the ones named)
    smf run <model>               run a model's whole chain; --stage / --from-stage / --from-step / --list
    smf jobs                      recent jobs (from the terminal or the dashboard), newest first
    smf cancel <job>              stop a running job and everything it started
    smf report [model]            the scorecard: one model in full, or every model side by side
    smf dashboard                 the local web dashboard (http://127.0.0.1:8787)
    smf mirrors check|sync        the files shared byte-for-byte with the API repo

Run it through the wrapper at the repo root (`.\\smf list`, or `./smf.ps1 list`), which always uses this repo's
own `.venv`; `python -m smf` works too when the right Python is already active.

It is only a front door. Every verb launches something that already exists - pipeline/registry.py says what a
model's steps are, pipeline/train_steps.py runs them, pipeline/run.py pulls data - so there is one description
of each model and nothing here re-implements a script (the rule in docs/pipeline_dashboard.md).
"""
