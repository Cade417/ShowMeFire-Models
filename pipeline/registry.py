"""Declarative registry of data sources and trainable models.

Adding a new puller or a new trainable model means adding one entry here -
nothing else in this package needs to change.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths

REPO_ROOT = Path(__file__).resolve().parent.parent

# Steps that accept --days-back (RTMA derives its window from local HRRR
# valid times instead - see scripts/backfill_rtma_for_hrrr.py).
STEPS_SUPPORTING_DAYS_BACK = {"synoptic", "hrrr", "rrfs"}


@dataclass
class DataSource:
    key: str
    label: str
    script: Path  # python script, or a .sh script run via bash
    manifest_path: Path
    manifest_key: str  # top-level dict key inside the manifest holding per-item records ("days"/"runs"/"analyses"/"cycles")
    default_days_back: Optional[int] = None
    supports_force: bool = True
    supports_window_args: bool = True  # --start/--end/--days-back/--limit/--workers; r2_restore supports none of these
    note: str = ""

    def available(self) -> bool:
        if self.script.suffix == ".sh":
            return self.script.exists() and bool(os.getenv("SMF_SSH_TARGET")) and bool(os.getenv("SMF_REMOTE_ARCHIVE_DIR"))
        return self.script.exists()

    def build_command(self, *, dry_run=False, days_back=None, start=None, end=None,
                       limit=None, workers=None, force=False) -> List[str]:
        if self.script.suffix == ".sh":
            # Git Bash / MSYS's bash.exe re-parses the raw Windows command
            # line itself (there's no real argv on Windows, every process
            # gets one string and parses it per its own rules) and treats
            # "\" + letter as an escape sequence, same as an interactive
            # shell would - confirmed live 2026-10-08 running this exact
            # command from the dashboard's subprocess.Popen (no shell
            # involved, so this isn't Python's doing). Forward slashes sidestep
            # it entirely and work identically on Windows.
            return ["bash", str(self.script).replace("\\", "/")]
        command = [sys.executable, str(self.script)]
        if self.supports_window_args:
            if start:
                command += ["--start", start]
            if end:
                command += ["--end", end]
            if days_back is not None and self.key in STEPS_SUPPORTING_DAYS_BACK:
                command += ["--days-back", str(days_back)]
            if limit is not None:
                command += ["--limit", str(limit)]
            if workers is not None:
                command += ["--workers", str(workers)]
        if dry_run:
            command.append("--dry-run")
        if force and self.supports_force:
            command.append("--force")
        return command


DATA_SOURCES: List[DataSource] = [
    DataSource(
        key="r2_restore", label="Restore from local R2 mirror (no network)",
        script=REPO_ROOT / "pipeline" / "r2_restore.py",
        manifest_path=paths.DATA_ROOT / "r2_restore_manifest.json",
        manifest_key="restored", supports_force=False, supports_window_args=False,
        note="Materializes whatever scripts/migration/r2_pull.py already pulled from R2 into the "
             "working cache dirs, before any of the sources below hit the network. Covers hrrr/rrfs/"
             "observations only - RTMA comes from the day_restore step below (see pipeline/r2_restore.py).",
    ),
    DataSource(
        key="day_restore", label="Restore nightly day-archive bundles (no network)",
        script=REPO_ROOT / "pipeline" / "day_restore.py",
        manifest_path=paths.DATA_ROOT / "day_restore_manifest.json",
        manifest_key="restored", supports_force=False,
        note="Unpacks the day-archive zips under SMF_DATA_ROOT/r2_pull/day-archive into cache/ (hrrr, rtma, rrfs, "
             "ensemble) and archive/ (raw_data, forecasts), verified against each bundle's manifest sha256s. Unlike "
             "r2_restore this includes RTMA and the ensemble members. Never overwrites existing files.",
    ),
    DataSource(
        key="synoptic", label="Synoptic station observations",
        script=REPO_ROOT / "scripts" / "backfill_synoptic.py",
        manifest_path=paths.ARCHIVE_RAW_DATA_DIR / "backfill_manifest.json",
        manifest_key="days", default_days_back=14,
    ),
    DataSource(
        key="hrrr", label="HRRR runs (cropped to Missouri)",
        script=REPO_ROOT / "scripts" / "backfill_hrrr.py",
        manifest_path=paths.CACHE_HRRR_DIR / "backfill_manifest.json",
        manifest_key="runs", default_days_back=21,
    ),
    DataSource(
        key="rtma", label="RTMA analyses for cached HRRR runs",
        script=REPO_ROOT / "scripts" / "backfill_rtma_for_hrrr.py",
        manifest_path=paths.CACHE_RTMA_DIR / "backfill_manifest.json",
        manifest_key="analyses", default_days_back=None,
        note="Window is derived from local HRRR valid times, not a standalone lookback.",
    ),
    DataSource(
        key="rrfs", label="RRFS cycles (noaa-rrfs-ops-pds)",
        script=REPO_ROOT / "scripts" / "backfill_rrfs.py",
        manifest_path=paths.CACHE_RRFS_DIR / "backfill_manifest.json",
        manifest_key="cycles", default_days_back=21,
        note="Only the 00/06/12/18 UTC cycles exist; bucket starts 2026-08-12, nothing before that.",
    ),
    # FV3-HIRES (HiResW FV3) is retired - NOAA no longer serves it - so it is deliberately not a
    # data source anymore (the API's forecast_v1 and the FWSI blend dropped it too).
    # scripts/capture_fv3hires.py stays on disk, unreferenced, for the history already captured.
    DataSource(
        key="archives", label="Archive zip pull (server rsync)",
        script=REPO_ROOT / "scripts" / "pull_archives.sh",
        manifest_path=paths.ARCHIVE_ZIPS_DIR,  # not a JSON manifest - status.py lists files directly
        manifest_key="",
        note="Requires SMF_SSH_TARGET/SMF_REMOTE_ARCHIVE_DIR; not applicable when the training machine has no upstream server.",
    ),
]

DATA_SOURCES_BY_KEY = {source.key: source for source in DATA_SOURCES}

# Order used by pipeline/run.py: r2_restore first (pure local file copy, no
# network - fills in whatever's already sitting in the pulled R2 mirror so
# the network-bound steps below have less to actually fetch), then Synoptic
# obs -> HRRR -> RTMA-for-HRRR (RTMA's window depends on locally cached HRRR
# valid times, so HRRR must run first). RRFS/archives are independent.
SEQUENCED_STEPS = ("r2_restore", "day_restore", "synoptic", "hrrr", "rtma")
INDEPENDENT_STEPS = ("rrfs", "archives")


@dataclass
class TrainStep:
    """One command in a multi-step training chain (see TrainTarget.steps)."""
    label: str
    module: Optional[str] = None
    script: Optional[Path] = None
    args: List[str] = field(default_factory=list)

    def available(self) -> bool:
        return True if self.module else bool(self.script and self.script.exists())

    def build_command(self, args: Optional[List[str]] = None) -> List[str]:
        """`args` overrides self.args - used by pipeline/train_steps.py once placeholders are resolved."""
        args = self.args if args is None else args
        if self.module:
            return [sys.executable, "-m", self.module, *args]
        return [sys.executable, str(self.script), *args]


@dataclass
class TrainTarget:
    model_type: str
    label: str
    # Either a single script (list of [python_exe, script_path, *extra_args])
    # or a python -m module invocation - both run as a plain subprocess.
    module: Optional[str] = None
    script: Optional[Path] = None
    extra_args: List[str] = field(default_factory=list)
    cwd: Path = REPO_ROOT
    note: str = ""
    # Families with no single entrypoint (the spatial/station fits) list their
    # steps here instead. The target still runs as ONE subprocess
    # (`python -m pipeline.train_steps <model_type>`), which runs the steps in
    # order and stops at the first failure, so the dashboard, job log and CLI
    # all treat it exactly like a single-script target.
    steps: List[TrainStep] = field(default_factory=list)

    def available(self) -> bool:
        if self.steps:
            return all(step.available() for step in self.steps)
        if self.module:
            return True  # resolved at run time by -m; failure surfaces in the job log
        return bool(self.script and self.script.exists())

    def build_command(self) -> List[str]:
        if self.steps:
            return [sys.executable, "-m", "pipeline.train_steps", self.model_type]
        if self.module:
            return [sys.executable, "-m", self.module, *self.extra_args]
        return [sys.executable, str(self.script), *self.extra_args]


TRAIN_TARGETS: List[TrainTarget] = [
    TrainTarget(
        model_type="fuel_moisture", label="Fuel moisture (XGBoost)",
        script=REPO_ROOT / "pipelines" / "retrain_fuel_moisture.py",
    ),
    TrainTarget(
        model_type="ensemble_fire_danger", label="Ensemble fire danger (HREF/REFS)",
        module="ensemble_fire_danger.retrain",
    ),
    TrainTarget(
        model_type="fire_outlook", label="Seven-day fire outlook (verification + calibration)",
        module="fire_outlook.retrain",
        note="Needs verification records exported by the fire-outlook worker in SMF_DATA_ROOT/fire_outlook/verification",
    ),
    TrainTarget(
        model_type="fire_weather_index", label="Fire weather danger index (calibration)",
        script=REPO_ROOT / "fire_weather_index" / "calibrate.py",
    ),
    TrainTarget(
        model_type="fire_weather_ml", label="Fire weather ML (station-hour emulator)",
        script=REPO_ROOT / "fire_weather_ml" / "fit_model.py",
    ),
    TrainTarget(
        model_type="fire_risk_fusion", label="Fire risk fusion (Poisson GLM)",
        script=REPO_ROOT / "risk_fusion" / "fit_glm.py",
    ),
    TrainTarget(
        model_type="detection_dataset", label="Detection confidence dataset (SMF feedback + NERIS + ML variables)",
        module="detection_dataset.build",
        note="Needs the API's export_detection_training_data.py output in SMF_DATA_ROOT/fire_labels",
    ),
    TrainTarget(
        model_type="detection_confidence_v2", label="Vegetation-fire confidence v2 (reviewed labels, shadow candidate)",
        module="detection_dataset.confidence_v2.train",
        note="Fits nothing until human-reviewed negatives exist; writes a beta bundle for SHADOW scoring only",
    ),
]


def _step(label: str, relative_script: str, *args: str) -> TrainStep:
    return TrainStep(label=label, script=REPO_ROOT / relative_script, args=list(args))


# Step orders below come from docs/spatial_fuel_moisture_runbook.md, checked
# against each script's own argparse/prerequisites (2026-11-05). Placeholders
# ({env:...}, {latest:...}) are resolved by pipeline/train_steps.py. Every one
# of these is resumable from a failed step: python -m pipeline.train_steps <type> --from-step N
_ALIGNED_DATA_STEPS = [
    _step("Build aligned station dataset", "spatial/build_aligned_dataset.py", "--max-initial-age-hours", "3"),
    _step("Coverage report", "spatial/coverage_report.py"),
    _step("Baseline metrics", "spatial/evaluate_baselines.py"),
]
_STATION_CHECKPOINT = "{latest:models/experiments/station_selected_*.pt}"

TRAIN_TARGETS += [
    TrainTarget(
        model_type="fire_danger", label="Fire danger XGBoost (standalone)",
        script=REPO_ROOT / "fire-danger-model" / "run_pipeline.py",
        note="Standalone prep + train + evaluate under SMF_DATA_ROOT/fire-danger-model; registers nothing and no "
             "live code loads a registry fire_danger model. Needs data/final_training_data.csv (fuel-moisture data prep).",
    ),
    TrainTarget(
        model_type="fuel_moisture_station_sequence", label="Station-sequence fuel moisture (pre-guard)",
        steps=[
            *_ALIGNED_DATA_STEPS,
            _step("Tune + select checkpoint (12 configs x 3 folds, resumable)", "spatial/tune_station_sequence.py"),
            _step("Evaluate selected checkpoint on the locked holdout", "spatial/evaluate_station_candidate.py",
                  "--checkpoint", _STATION_CHECKPOINT),
            _step("Spatial/station gate", "spatial/check_spatial_gate.py"),
            _step("Register local beta", "spatial/register_station_candidate.py", "--checkpoint", _STATION_CHECKPOINT),
        ],
        note="Torch; CUDA used if available (run spatial/env_check.py first for a full run). Registers locally only "
             "if the final evaluation passes. The checkpoint passed on is the newest station_selected_*.pt.",
    ),
    TrainTarget(
        model_type="fuel_moisture_station_hybrid", label="Station hybrid V3 (search, fit, calibrate)",
        steps=[
            _step("Build aligned station dataset", "spatial/build_aligned_dataset.py", "--max-initial-age-hours", "3"),
            _step("Search (resumable)", "spatial/search_hybrid_station.py"),
            _step("Fit candidate", "spatial/fit_hybrid_station.py"),
            _step("Calibrate", "spatial/calibrate_hybrid_station.py"),
            _step("Final evaluation", "spatial/evaluate_hybrid_station.py"),
            _step("Hybrid gate", "spatial/check_hybrid_gate.py"),
            _step("Register local beta", "spatial/register_hybrid_station.py"),
        ],
        note="Torch + XGBoost. The final evaluation refuses to overwrite an existing report, so a full re-run needs "
             "the old hybrid_v3 report/candidate moved aside first. Not wired to promotion anywhere yet.",
    ),
    TrainTarget(
        model_type="fuel_moisture_station_guarded", label="V4 guarded (builds a SHADOW candidate)",
        steps=[
            _step("Validate precipitation rebuild", "spatial/validate_precip_rebuild.py"),
            _step("Enrich V4 dataset", "spatial/enrich_v4_dataset.py"),
            _step("Prepare V4 split", "spatial/prepare_v4.py"),
            _step("Search base model (resumable)", "spatial/search_v4_base.py"),
            _step("Search residual model (resumable)", "spatial/search_v4_residual.py", "--epochs", "25", "--patience", "5"),
            _step("Fit candidate", "spatial/fit_v4.py"),
            _step("Calibrate", "spatial/calibrate_v4.py"),
            _step("Development evaluation", "spatial/evaluate_v4_development.py"),
            _step("Export shadow bundle", "spatial/shadow_export_v4.py"),
        ],
        note="Stops at the shadow export: local registration (register_v4.py) needs 30+ days of prospective evidence "
             "and a passing write-once prospective report, so it is deliberately not a step. Needs the precipitation "
             "aligned dataset and reports/hybrid_v3_split_manifest.json (run the hybrid search first). enrich/fit/"
             "calibrate refuse to overwrite earlier output. check_v4_gate.py and register_v4.py default to "
             "different evaluation filenames - pass --evaluation explicitly when running them by hand.",
    ),
    TrainTarget(
        model_type="fuel_moisture_station_summer_guarded", label="V5 summer-guarded (offline beta)",
        steps=[
            _step("Prepare V5 split", "spatial/prepare_v5.py"),
            _step("Search (resumable)", "spatial/search_v5.py"),
            _step("Fit candidate", "spatial/fit_v5.py"),
            _step("Offline policy-V2 evaluation", "spatial/evaluate_v5_offline_v2.py"),
            _step("Register local beta", "spatial/register_v5_beta.py"),
        ],
        note="Needs the V4 dataset and reports/v4_precipitation-v1_split_manifest.json (from prepare_v4.py). fit_v5 "
             "refuses a non-empty candidate dir and the offline evaluation refuses to overwrite its report.",
    ),
    TrainTarget(
        model_type="fire_behavior_static", label="Fire-behavior static bundle (LANDFIRE + 3DEP)",
        steps=[
            _step("Download LANDFIRE + 3DEP rasters", "static_features/download_fire_behavior_assets.py",
                  "--email", "{env:SMF_LFPS_EMAIL}", "--landfire-release", "{env:SMF_LANDFIRE_RELEASE}"),
            _step("Build bundle", "static_features/build_fire_behavior_bundle.py",
                  "--hrrr", "{env:SMF_REFERENCE_HRRR}", "--version", "{env:SMF_FIRE_BEHAVIOR_VERSION}"),
            _step("Register local beta", "pipelines/register_fire_behavior_static.py",
                  "--bundle", "{latest:static/bundles/fire_behavior_static_*.nc}"),
        ],
        note="Needs SMF_LFPS_EMAIL, SMF_LANDFIRE_RELEASE (e.g. LF2024), SMF_REFERENCE_HRRR (a cropped HRRR .nc; "
             "static_features/download_reference_hrrr.py makes one) and SMF_FIRE_BEHAVIOR_VERSION. Asset-only: "
             "not trained.",
    ),
]
# NOT registered: fuel_moisture_spatial. Its ablation step (spatial/run_ablation.py)
# calls train_spatial._gate(), which reads reports/sequence_metrics.json - a file
# nothing in this repo writes - so the step cannot pass without --force, which the
# runbook forbids for a registrable candidate. Run its steps by hand per
# docs/spatial_fuel_moisture_runbook.md until that is resolved.

TRAIN_TARGETS_BY_TYPE = {target.model_type: target for target in TRAIN_TARGETS}


def detection_confidence_target() -> Optional[TrainTarget]:
    """The detection-confidence model lives in the sibling api/ repo, not
    here. Only returns a target if SMF_API_REPO_ROOT is set and points at a
    real checkout - otherwise callers should show it as "not configured"
    rather than erroring."""
    api_root = os.getenv("SMF_API_REPO_ROOT", "").strip()
    if not api_root:
        return None
    script = Path(api_root) / "detection-confidence-model" / "retrain.py"
    if not script.exists():
        return None
    return TrainTarget(
        model_type="detection_confidence", label="Detection confidence (XGBoost)",
        script=script, cwd=script.parent.parent,
        note=f"Resolved from SMF_API_REPO_ROOT={api_root}",
    )
