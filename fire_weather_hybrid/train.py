"""Resumable candidate training. Real spatial examples are mandatory for release.

Panel: Parquet/CSV with FEATURES, issued_at, valid_time, available_at and
target_<task> columns. Spatial shards: NPZ inputs (N,C,H,W), residuals
(N,2,H,W), masks, and JSON provenance documenting chronological out-of-fold
base models. They contain measured/reference targets, never pseudo-observations.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import numpy as np
import pandas as pd
from .contracts import FEATURES, GRID
from .risk import fit_scale
from .splits import partitions, rolling_folds
from .trees import fit_task, sha256
from .verification import continuous, binary
from .corrections import matrix as correct_matrix

SPATIAL_CHANNELS = ("ros_m_min", "intensity_kw_m", "temp_c", "rh_pct", "wind_speed_ms", "fm10_pct",
                    "slope_deg", "canopy_cover_pct", "burnable_fraction")
WEATHER_TASKS=("temp_c_residual","rh_pct_residual","wind_speed_ms_residual")
FUEL_TASKS=tuple(f"fm{size}_pct_residual" for size in (1,10,100,1000))
BEHAVIOR_TASKS=("ros_m_min","intensity_kw_m","red_flag")


def predicted(model,x,name):
    values=model.predict_proba(x)[:,1] if name=="red_flag" else model.predict(x)
    return np.maximum(np.expm1(values),0) if name in BEHAVIOR_TASKS[:2] else values


def stack(frame,raw,fitting,*,rounds,seed,directory):
    """Nested chronological cross-fitting keeps correction targets out of behavior inputs.

    Weather corrections precede fuel residuals, matching the runtime. Burn-in
    rows with no earlier correction model are excluded from downstream fitting.
    An outer fold calls this function using only that fold's fitting episodes.
    """
    models={};oof={};x=raw.copy();eligible=np.asarray(fitting).copy()
    for names in (WEATHER_TASKS,FUEL_TASKS):
        stage_models={};stage_oof={}
        available_names=[name for name in names if f"target_{name}" in frame and np.sum(eligible & np.isfinite(frame[f"target_{name}"]))>=30]
        # Use common labeled episodes for this stage. The historical archive
        # starts temperature/wind metadata months after its RH records.
        inner_domain=eligible.copy()
        for name in available_names:inner_domain &= np.isfinite(frame[f"target_{name}"])
        for name in names:
            col=f"target_{name}"
            if col not in frame: continue
            target=frame[col].to_numpy(float)
            if np.sum(eligible & np.isfinite(target))<30: continue
            model=fit_task(x[eligible],target[eligible],seed=seed,rounds=rounds)
            model.save_model(directory/f"{name}.json")
            stage_models[name]=model
            forecast=np.full(len(frame),np.nan)
            for inner_fit,inner_valid in rolling_folds(frame,inner_domain):
                if np.sum(inner_fit & np.isfinite(target))<30 or not inner_valid.any():continue
                inner=fit_task(x[inner_fit],target[inner_fit],seed=seed,rounds=rounds)
                forecast[inner_valid]=inner.predict(x[inner_valid])
            stage_oof[name]=forecast
        if stage_models:
            residuals={name:np.where(fitting,stage_oof[name],model.predict(x)) for name,model in stage_models.items()}
            eligible &= np.logical_and.reduce([np.isfinite(stage_oof[name]) for name in stage_models])
            x=correct_matrix(x,residuals)
        models.update(stage_models);oof.update(stage_oof)
    for name in BEHAVIOR_TASKS:
        col=f"target_{name}"
        if col not in frame:continue
        target=frame[col].to_numpy(float)
        valid=eligible & np.isfinite(target)
        if valid.sum()<30 or (name=="red_flag" and len(np.unique(target[valid]))<2):continue
        transformed=np.log1p(np.maximum(target,0)) if name in BEHAVIOR_TASKS[:2] else target
        model=fit_task(x[eligible],transformed[eligible],classifier=name=="red_flag",seed=seed,rounds=rounds)
        model.save_model(directory/f"{name}.json");models[name]=model
    return models,x,eligible,oof


def transform(raw,models):
    x=raw.copy()
    for names in (WEATHER_TASKS,FUEL_TASKS):
        x=correct_matrix(x,{name:models[name].predict(x) for name in names if name in models})
    return x


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def train_spatial(shard_root, output, *, epochs=15, seed=42):
    import torch
    import onnxruntime as ort
    from .unet import ResidualUNet, masked_loss
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    root = Path(shard_root)
    evidence = json.loads((root/"manifest.json").read_text())
    if evidence.get("channels") != list(SPATIAL_CHANNELS) or evidence.get("out_of_fold") is not True:
        raise ValueError("spatial shards require the exact channel contract and OOF provenance")
    if evidence.get("target_kind") not in {"physical_reference", "observed_behavior"}:
        raise ValueError("unsupported spatial target provenance")
    files = [root/name for name in evidence["training_shards"]]
    validation_files=[root/name for name in evidence.get("validation_shards",[])]
    if not validation_files:raise ValueError("chronologically separated spatial validation shards are required")
    if not files:
        raise ValueError("no spatial training shards")
    for path in files+validation_files:
        if root.resolve() not in path.resolve().parents or sha256(path) != evidence["checksums"].get(path.name):
            raise ValueError("spatial shard checksum/path mismatch")
    # Streaming moments avoid concatenating statewide training tensors in RAM.
    total, count, square = np.zeros(len(SPATIAL_CHANNELS)), np.zeros(len(SPATIAL_CHANNELS)), np.zeros(len(SPATIAL_CHANNELS))
    for path in files:
        with np.load(path, allow_pickle=False) as shard:
            x = shard["inputs"].astype(float)
            valid = np.isfinite(x)
            total += np.where(valid, x, 0).sum(axis=(0, 2, 3))
            square += np.where(valid, x*x, 0).sum(axis=(0, 2, 3))
            count += valid.sum(axis=(0, 2, 3))
    if np.any(count == 0):
        raise ValueError("a spatial channel has no finite training values")
    mean = total/count
    std = np.sqrt(np.maximum(square/count-mean*mean, 1e-6))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ResidualUNet(len(SPATIAL_CHANNELS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    losses = []
    validation_losses=[];best_loss=float("inf");best_state=None;best_epoch=0
    sample = None
    def evaluate():
        model.eval();losses=[];baseline=[];count=0
        with torch.no_grad():
            for path in validation_files:
                with np.load(path,allow_pickle=False) as shard:
                    for index in range(len(shard["inputs"])):
                        x=np.nan_to_num((shard["inputs"][index:index+1]-mean[None,:,None,None])/std[None,:,None,None]).astype("float32")
                        y=torch.from_numpy(shard["residuals"][index:index+1].astype("float32")).to(device)
                        mask=torch.from_numpy(shard["mask"][index:index+1]).to(device)
                        n=int((mask & torch.isfinite(y)).sum())
                        if not n:continue
                        p=model(torch.from_numpy(x).to(device))
                        losses.append(float(masked_loss(p,y,mask).cpu())*n)
                        baseline.append(float(masked_loss(torch.zeros_like(y),y,mask).cpu())*n);count+=n
        if not count:raise ValueError("no spatial validation labels")
        return float(sum(losses)/count),float(sum(baseline)/count),count
    for epoch in range(epochs):
        model.train()
        epoch_losses = []
        for path in random.sample(files, len(files)):
            with np.load(path, allow_pickle=False) as shard:
                for index in np.random.permutation(len(shard["inputs"])):
                    x = shard["inputs"][index:index+1]
                    x = np.nan_to_num((x-mean[None,:,None,None])/std[None,:,None,None]).astype("float32")
                    y = shard["residuals"][index:index+1].astype("float32")
                    mask = shard["mask"][index:index+1]
                    if not np.any(mask & np.isfinite(y)):
                        continue
                    sample = x
                    optimizer.zero_grad()
                    loss = masked_loss(model(torch.from_numpy(x).to(device)), torch.from_numpy(y).to(device), torch.from_numpy(mask).to(device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
                    optimizer.step()
                    epoch_losses.append(float(loss.detach().cpu()))
        if not epoch_losses:
            raise ValueError("no valid spatial supervision")
        losses.append(float(np.mean(epoch_losses)))
        validation_loss,baseline,count=evaluate();validation_losses.append(validation_loss)
        if validation_loss<best_loss:
            best_loss=validation_loss;best_epoch=epoch+1
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        print(json.dumps({"stage": "unet", "epoch": epoch+1, "loss": losses[-1],"validation_loss":validation_loss}), flush=True)
        if epoch+1-best_epoch>=5:break
    model.load_state_dict(best_state)
    validation_loss,baseline,count=evaluate()
    model = model.cpu().eval()
    torch.save(model.state_dict(), output/"spatial.pt")
    inputs = torch.from_numpy(sample)
    torch.onnx.export(model, inputs, output/"spatial.onnx", input_names=["features"], output_names=["residuals"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={"features": {0: "batch", 2: "height", 3: "width"}, "residuals": {0: "batch", 2: "height", 3: "width"}})
    with torch.no_grad():
        expected = model(inputs).numpy()
    actual = ort.InferenceSession(str(output/"spatial.onnx"), providers=["CPUExecutionProvider"]).run(None, {"features": sample})[0]
    parity = float(np.max(abs(expected-actual)))
    if parity > 1e-4:
        raise ValueError(f"ONNX parity failure: {parity}")
    return {"channels": list(SPATIAL_CHANNELS), "mean": mean.tolist(), "std": std.tolist(),
            "epochs": len(losses),"best_epoch":best_epoch, "losses": losses,"validation_losses":validation_losses,
            "validation":{"status":"evaluated","metric":"masked log1p SmoothL1","hybrid_loss":validation_loss,"tree_only_loss":baseline,"samples":count,"improved":validation_loss<baseline,"scope":"held-out sparse physical references, not observed fire growth"},
            "onnx_max_absolute_error": parity, "device": device,
            "supervision": evidence["target_kind"], "out_of_fold": True}


def train(panel_path, output, *, spatial=None, rounds=250, epochs=15, seed=42, risk_scale=None, native_data_root=None, spatial_hours=24, landscape=None):
    panel_path, output = Path(panel_path), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/"bundle.json").exists():
        raise ValueError("candidate already finalized; choose a new output directory")
    frame = pd.read_parquet(panel_path) if panel_path.suffix == ".parquet" else pd.read_csv(panel_path)
    split = partitions(frame)
    if any(not mask.any() for mask in split.values()):
        raise ValueError("empty purged partition")
    missing = set(FEATURES)-set(frame)
    if missing:
        raise ValueError(f"missing feature columns: {sorted(missing)}")
    x = frame[list(FEATURES)].to_numpy("float32")
    tasks,reports,oof={},{},{}
    models,corrected,eligible,correction_oof=stack(frame,x,split["train"],rounds=rounds,seed=seed,directory=output)
    oof.update(correction_oof)
    # Outer folds exclude every supervised episode from all correction and
    # behavior fits. Saved stacks are also used by the native spatial builder.
    for fold_index,(fitting,validating) in enumerate(rolling_folds(frame,split["train"])):
        folder=output/"folds"/str(fold_index);folder.mkdir(parents=True,exist_ok=True)
        fold_models,_,_,_=stack(frame,x,fitting,rounds=rounds,seed=seed,directory=folder)
        future=transform(x[validating],fold_models)
        for name in BEHAVIOR_TASKS:
            if name in fold_models:
                oof.setdefault(name,np.full(len(frame),np.nan))[validating]=predicted(fold_models[name],future,name)
    uncertainty={"coverage":.9,"scope":"single-variable station error; not joint trajectory coverage","tasks":{}}
    for name in (*WEATHER_TASKS,*FUEL_TASKS,*BEHAVIOR_TASKS):
        col=f"target_{name}"
        if name not in models:
            reports[name]={"status":"deferred","reason":"insufficient causal labels or event classes"}
            continue
        model=models[name];classifier=name=="red_flag"
        target=frame[col].to_numpy(float)
        spec={"classifier":classifier,"log1p":name in BEHAVIOR_TASKS[:2]}
        # Calibration is a distinct reserved partition. Never fit on test labels.
        inputs=x if name in WEATHER_TASKS else transform(x,{k:v for k,v in models.items() if k in WEATHER_TASKS}) if name in FUEL_TASKS else corrected
        probabilities=predicted(model,inputs,name)
        if classifier:
            rows=split["calibration"] & np.isfinite(target)
            counts=[int(np.sum(target[rows]==label)) for label in (0,1)]
            if min(counts)>=30:
                from sklearn.isotonic import IsotonicRegression
                iso=IsotonicRegression(out_of_bounds="clip").fit(probabilities[rows],target[rows])
                spec["calibration"]={"method":"isotonic","x":iso.X_thresholds_.tolist(),"y":iso.y_thresholds_.tolist()}
                probabilities=iso.predict(probabilities)
            else:spec["calibration_status"]="deferred: fewer than 30 labels in each calibration class"
        else:
            bins=[]
            for low,high in ((0,6),(6,12),(12,24),(24,49)):
                rows=split["calibration"] & (frame.lead_hour>=low) & (frame.lead_hour<high) & np.isfinite(target) & np.isfinite(probabilities)
                error=np.abs(target[rows]-probabilities[rows]);n=len(error)
                bins.append({"lead_start":low,"lead_end":high,"samples":n,"absolute_error_radius":float(np.quantile(error,min(1,np.ceil((n+1)*.9)/n),method="higher")) if n>=30 else None})
            uncertainty["tasks"][name]=bins
        reports[name]={part:(binary if classifier else continuous)(target[rows],probabilities[rows]) for part,rows in split.items() if part!="train"}
        if not classifier:
            reports[name]["zero_residual_baseline"]={part:continuous(target[rows],np.zeros(rows.sum())) for part,rows in split.items() if part!="train"} if name.endswith("_residual") else None
        tasks[name]=spec
        print(json.dumps({"stage":"trees","task":name,"metrics":reports[name]}),flush=True)
    write_json(output/"uncertainty.json",uncertainty)
    if not {"ros_m_min", "intensity_kw_m"} <= tasks.keys():
        raise ValueError("both physical behavior targets are required")
    pd.DataFrame({"issued_at": frame.issued_at, "valid_time": frame.valid_time, "station_id": frame.get("station_id"),
                  **{f"oof_{key}": value for key, value in oof.items()}}).to_parquet(output/"oof.parquet", index=False)
    if risk_scale:
        scale = json.loads(Path(risk_scale).read_text())
    else:
        rows = split["train"]
        scale = fit_scale(frame.target_ros_m_min[rows].to_numpy(), frame.target_intensity_kw_m[rows].to_numpy(),
                          frame.reference_weight[rows].to_numpy() if "reference_weight" in frame else None)
        scale["reference_scope"] = "station-diagnostic" if "reference_weight" not in frame else "provided-area-time-weights"
    write_json(output/"risk_scale.json", scale)
    report = {"metrics": reports, "partitions": {k: int(v.sum()) for k,v in split.items()},
              "prospective_shadow": {"status": "deferred", "required_days": 30},
              "spatial_ablation": {"status": "pending_spatial_validation"}, "nfdrs_parity": {"status": "native-engine regression tested; full-grid evidence separate"},
              "causal_behavior_training_rows":int(eligible.sum()), "stack_order":["weather","fuel","behavior","spatial"],
              "independent_behavior_truth": {"status": "deferred"}, "public_eligible": False}
    panel_manifest = panel_path.with_suffix(".manifest.json")
    if panel_manifest.exists():
        report["input_evidence"] = json.loads(panel_manifest.read_text())
    report["availability_recorded"] = not bool(frame.get("legacy_availability_assumed", pd.Series(False,index=frame.index)).any())
    write_json(output/"evaluation.json", report)
    if native_data_root is not None:
        from .spatial_data import build
        spatial = output/"spatial-data"
        build(frame, output, native_data_root, spatial, max_hours=spatial_hours,landscape=landscape)
    if spatial is None:
        write_json(output/"training_status.json", {"state": "awaiting_spatial_data", "tasks": tasks,
                                                   "reason": "A trained U-Net is mandatory; no release bundle was created."})
        return report
    spatial_contract = train_spatial(spatial, output, epochs=epochs, seed=seed)
    report["spatial_ablation"]=spatial_contract["validation"]
    write_json(output/"evaluation.json",report)
    assets = [f"{key}.json" for key in tasks]+["uncertainty.json","spatial.onnx", "spatial.pt", "risk_scale.json", "evaluation.json", "oof.parquet"]
    manifest = {"schema": "fire-weather-hybrid-v1", "model_type": "fire_weather_hybrid", "advisory_only": True,
                "version": output.name, "created_at": datetime.now(timezone.utc).isoformat(), "features": list(FEATURES),
                "grid_fingerprint": GRID.fingerprint,
                "tasks": tasks, "spatial": spatial_contract, "seed": seed, "panel_sha256": sha256(panel_path),
                "evidence_status": "experimental", "checksums": {name: sha256(output/name) for name in assets}}
    write_json(output/"bundle.json", manifest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spatial", type=Path)
    parser.add_argument("--risk-scale", type=Path)
    parser.add_argument("--rounds", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--native-data-root", type=Path, help="Build masked OOF spatial examples from native HRRR archives")
    parser.add_argument("--landscape",type=Path,help="Checksum-bound native-source canonical 1km landscape")
    parser.add_argument("--spatial-hours", type=int, default=24)
    args = parser.parse_args()
    train(args.panel, args.output, spatial=args.spatial, rounds=args.rounds, epochs=args.epochs, risk_scale=args.risk_scale,
          native_data_root=args.native_data_root, spatial_hours=args.spatial_hours,landscape=args.landscape)

