"""Real native-weather patches with sparse physical-reference supervision.

The migrated archive supports a diagnostic experiment, not a validated 1 km
downscaling claim. No interpolated labels are used: only actual station/reference
positions contribute to the loss. Base regressors exclude each supervised episode.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyproj
import xarray as xr
import xgboost as xgb
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from .contracts import GRID, FEATURES, feature_matrix
from .train import transform
from .regrid import remap
from .splits import partitions, rolling_folds
from .train import SPATIAL_CHANNELS, write_json
from .trees import sha256


def regular_grid(ds, crs=None):
    if crs is None:
        crs = next((pyproj.CRS.from_cf(ds[name].attrs) for name in ds.variables
                    if ds[name].attrs.get("grid_mapping_name")), None)
    if crs is None:
        raise ValueError("native source requires a CF CRS")
    if "latitude" in ds and "longitude" in ds:
        transformer = pyproj.Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        xx, yy = transformer.transform(((ds.longitude.values+180)%360)-180, ds.latitude.values)
        x, y = np.median(xx, axis=0), np.median(yy, axis=1)
    else:
        x, y = ds.x.values, ds.y.values
    dx, dy = abs(float(np.median(np.diff(x)))), abs(float(np.median(np.diff(y))))
    return crs, from_origin(float(min(x)-dx/2), float(max(y)+dy/2), dx, dy), bool(y[0] < y[-1]), bool(x[0] > x[-1])


def project(data, geometry, kind="continuous"):
    crs, transform, flip_y, flip_x = geometry
    values = np.asarray(data, "float32")
    if flip_y:
        values = values[::-1]
    if flip_x:
        values = values[:,::-1]
    return remap(values, transform, crs, kind=kind)


def static_grid(data_root,landscape=None):
    if landscape is not None:
        path=Path(landscape)
        evidence=json.loads(path.with_suffix(".json").read_text())
        if sha256(path)!=evidence["sha256"]:raise ValueError("landscape checksum mismatch")
        with xr.open_dataset(path) as ds:
            if ds.attrs.get("grid_fingerprint")!=GRID.fingerprint:raise ValueError("landscape grid mismatch")
            return {name:ds[name].values for name in ("elevation_m","slope_deg","aspect_sin","aspect_cos","canopy_cover_pct","canopy_height_m","fuel_model_code","burnable_fraction")},path
    path = Path(data_root)/"static/bundles/fire_behavior_static_2026.4.nc"
    with xr.open_dataset(path) as ds:
        geometry = regular_grid(ds, pyproj.CRS.from_wkt(ds.attrs["crs_wkt"]))
        output = {}
        for name, original in {"elevation_m":"elevation_m", "slope_deg":"slope_degrees", "aspect_sin":"aspect_sin", "aspect_cos":"aspect_cos",
            "canopy_cover_pct":"canopy_cover_pct", "canopy_height_m":"canopy_height_m", "fuel_model_code":"fuel_model_fbfm40"}.items():
            output[name] = project(ds[original].values, geometry, "category" if name == "fuel_model_code" else "continuous")
        fuel = output["fuel_model_code"]
        output["burnable_fraction"] = np.where(np.isfinite(fuel), (~((fuel >= 91) & (fuel <= 99))).astype(float), np.nan)
    return output, path


def build(frame, candidate, data_root, output, *, max_hours=24, patch_size=32,landscape=None):
    candidate, data_root, output = Path(candidate), Path(data_root), Path(output)
    if max_hours < 4:
        raise ValueError("at least four spatial forecast hours required")
    output.mkdir(parents=True, exist_ok=True)
    frame = frame.copy()
    frame["issued_at"] = pd.to_datetime(frame.issued_at, utc=True)
    frame["valid_time"] = pd.to_datetime(frame.valid_time, utc=True)
    split = partitions(frame)
    statics, static_path = static_grid(data_root,landscape)
    folds = list(rolling_folds(frame, split["train"]))
    groups = []
    for index, (_, validating) in enumerate(folds):
        for key, group in frame[validating].groupby(["issued_at","valid_time"]):
            # These archive files carry the original 12Z initialization, one
            # hour earlier than the diagnostic availability/issuance assumption.
            init = key[0]-pd.Timedelta(hours=1)
            source = data_root/"cache/hrrr"/f"hrrr_{init:%Y%m%d}_{init:%H}z_f04-15.nc"
            if source.exists() and np.isfinite(group.target_ros_m_min).any():
                groups.append((key,index,group,source))
    groups.sort(key=lambda item:item[0])
    if len(groups) < 4:
        raise ValueError("too few native forecast hours for OOF spatial training")
    selected = [groups[index] for index in np.unique(np.linspace(0,len(groups)-1,min(max_hours,len(groups)),dtype=int))]
    inputs, residuals, masks, receipts = [], [], [], []
    transformer = pyproj.Transformer.from_crs("EPSG:4326",GRID.crs,always_xy=True)
    xx, yy = np.meshgrid(GRID.x,GRID.y)
    for (issued,valid),fold,group,source in selected:
        with xr.open_dataset(source,decode_timedelta=True) as ds:
            times = pd.to_datetime(ds.valid_time.values,utc=True)
            indices = np.flatnonzero(times == valid)
            if not len(indices):
                continue
            hour = ds.isel(step=int(indices[0]))
            geometry = regular_grid(hour)
            fields = dict(statics)
            for name, original in {"temp_c":"t2m","dewpoint_c":"d2m","rh_pct":"r2","gust_ms":"gust"}.items():
                if original in hour:
                    values = hour[original].values
                    if name in {"temp_c","dewpoint_c"}:
                        values = values-273.15
                    fields[name] = project(values,geometry)
            # Scalar speed avoids claiming a vector orientation where the
            # archived GRIB rotation flag is not recorded reliably.
            fields["wind_speed_ms"] = project(np.hypot(hour.u10.values,hour.v10.values),geometry)
        sx, sy = transformer.transform(group.lon.to_numpy(),group.lat.to_numpy())
        nearest = cKDTree(np.column_stack((sx,sy))).query(np.column_stack((xx.ravel(),yy.ravel())))[1]
        for name in ("fm10_pct","observation_age_hours","precip_mm"):
            fields[name] = group[name].to_numpy()[nearest].reshape(xx.shape).astype("float32")
        domain=np.zeros(xx.shape,bool)
        for station in group.itertuples():
            row,col=GRID.cell(station.lat,station.lon);r0,c0=row-patch_size//2,col-patch_size//2
            if r0>=0 and c0>=0 and r0+patch_size<=GRID.height and c0+patch_size<=GRID.width:
                domain[r0:r0+patch_size,c0:c0+patch_size]=True
        matrix = feature_matrix(fields,valid.to_pydatetime(),issued.to_pydatetime(),xx.shape)[domain.ravel()]
        corrections={}
        for path in (candidate/"folds"/str(fold)).glob("*_residual.json"):
            model=xgb.XGBRegressor(n_jobs=2);model.load_model(path);corrections[path.stem]=model
        matrix=transform(matrix,corrections)
        for name in ("temp_c","rh_pct","wind_speed_ms","fm10_pct"):
            fields[name][domain]=matrix[:,FEATURES.index(name)]
        for name in ("ros_m_min","intensity_kw_m"):
            model = xgb.XGBRegressor(n_jobs=2)
            model.load_model(candidate/"folds"/str(fold)/f"{name}.json")
            fields[name]=np.full(xx.shape,np.nan,"float32")
            fields[name][domain]=np.maximum(np.expm1(model.predict(matrix)),0)
        for station in group.itertuples():
            if not np.isfinite(station.target_ros_m_min) or not np.isfinite(station.target_intensity_kw_m):
                continue
            row,col = GRID.cell(station.lat,station.lon)
            r0,c0 = row-patch_size//2,col-patch_size//2
            if r0 < 0 or c0 < 0 or r0+patch_size > GRID.height or c0+patch_size > GRID.width:
                continue
            patch = np.stack([fields[name][r0:r0+patch_size,c0:c0+patch_size] for name in SPATIAL_CHANNELS])
            target,mask = np.full((2,patch_size,patch_size),np.nan,"float32"), np.zeros((2,patch_size,patch_size),bool)
            for channel,name in enumerate(("ros_m_min","intensity_kw_m")):
                target[channel,patch_size//2,patch_size//2] = np.log1p(getattr(station,f"target_{name}"))-np.log1p(fields[name][row,col])
                mask[channel,patch_size//2,patch_size//2] = True
            inputs.append(patch); residuals.append(target); masks.append(mask)
            receipts.append({"issued_at":issued.isoformat(),"valid_time":valid.isoformat(),"station":station.station_id,"base_fold":fold,
                             "native_source":source.name})
        print(json.dumps({"stage":"spatial-data","hour":valid.isoformat(),"patches":len(inputs)}),flush=True)
    if not inputs:
        raise ValueError("no supervised native-grid patches")
    stamps=pd.to_datetime([row["valid_time"] for row in receipts],utc=True)
    unique=np.sort(stamps.unique());cut=pd.Timestamp(unique[max(1,int(len(unique)*.75))])
    selectors={"train":stamps<cut-pd.Timedelta(hours=48),"validation":stamps>=cut}
    checksums={}
    for part,selector in selectors.items():
        if not selector.any():raise ValueError("spatial time split has no examples after 48-hour purge")
        shard=output/f"{part}.npz"
        np.savez_compressed(shard,inputs=np.asarray(inputs,"float32")[selector],residuals=np.asarray(residuals,"float32")[selector],mask=np.asarray(masks,bool)[selector])
        checksums[shard.name]=sha256(shard)
    write_json(output/"manifest.json",{"channels":list(SPATIAL_CHANNELS),"out_of_fold":True,"target_kind":"physical_reference",
        "training_shards":["train.npz"],"validation_shards":["validation.npz"],"checksums":checksums,"examples":receipts,
        "feature_channel_stage":"post_corrections",
        "split":{"method":"chronological with 48h purge","validation_start":cut.isoformat(),"counts":{k:int(v.sum()) for k,v in selectors.items()}},
        "static_sha256":sha256(static_path),"panel_sha256":sha256(candidate/"oof.parquet"),
        "limitations":["station-only sparse physical reference", "native-source terrain aggregated to 1 km" if landscape else "legacy gridded terrain resampled to 1 km", "no independent spatial skill claim",
                       "fuel state and rain predictors interpolated from causal station forecast rows"]})
    return output

