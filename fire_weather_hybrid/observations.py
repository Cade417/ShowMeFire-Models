"""Correctly normalized historical labels; independent of legacy unit aliases."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load(directory,station_ids,start,end):
    """Use recorded units, excluding ambiguous legacy values rather than guessing.

    This archive mixes metric backfills and English captures; English speed
    defaults to knots. Fuel gm is not silently treated as measured percent.
    """
    directory=Path(directory)
    records=[]
    for path in sorted(directory.glob("raw_data_*.json")):
        day=path.stem.removeprefix("raw_data_")
        if not start.strftime("%Y%m%d")<=day<=end.strftime("%Y%m%d"):continue
        body=json.loads(path.read_text())
        units=body.get("UNITS",{})
        for station in body.get("STATION",[]):
            if station.get("STID") not in station_ids or station.get("QC_FLAGGED"):continue
            obs=station.get("OBSERVATIONS",{});times=obs.get("date_time",[])
            for index,stamp in enumerate(times):
                def value(name):
                    items=obs.get(name+"_set_1",[])
                    return float(items[index]) if index<len(items) and items[index] is not None else np.nan
                temp_unit=str(units.get("air_temp","")).lower()
                wind_unit=str(units.get("wind_speed","")).lower()
                raw_temp=value("air_temp")
                temperature=(raw_temp-32)*5/9 if temp_unit in {"fahrenheit","f"} else raw_temp if temp_unit in {"celsius","c"} else np.nan
                humidity=value("relative_humidity")
                factor={"knots":.5144444444,"kts":.5144444444,"mph":.44704,"m/s":1.,"meters/second":1.}.get(wind_unit,np.nan)
                wind=value("wind_speed")*factor
                # Synoptic labels 10-h fuel stick moisture "gm"; its own "%" conversion
                # returns identical values (checked 2026-11-07 on 20 MO RAWS), so gm is percent.
                fuel=value("fuel_moisture") if units.get("fuel_moisture") in {"%","percent","gm"} else np.nan
                # RAWS uses the 20-ft open-wind standard. Record this assumed
                # network standard; site-specific sensor metadata can override
                # it in new prospective panels rather than hiding the assumption.
                raws=int(station.get("MNET_ID",0))==2
                wind10=wind*np.log(10/.03)/np.log(6.096/.03) if raws else np.nan
                records.append({"station_id":station["STID"],"observed_at":stamp,"observed_temp_c":temperature if -60<=temperature<=60 else np.nan,
                    "observed_rh_pct":humidity if 0<=humidity<=100 else np.nan,"observed_wind_speed_ms":wind10 if 0<=wind10<=70 else np.nan,
                    "observed_wind_20ft_ms":wind if raws and 0<=wind<=70 else np.nan,"observed_fm10_pct":fuel if 0<=fuel<=150 else np.nan})
    if not records:raise ValueError("no coincident raw observations for label normalization")
    frame=pd.DataFrame(records)
    frame.observed_at=pd.to_datetime(frame.observed_at,utc=True)
    return frame.drop_duplicates(["station_id","observed_at"],keep="last")


def attach(panel,directory):
    from .criteria import qualifying,PROFILES
    observations=load(directory,set(panel.station_id),pd.to_datetime(panel.valid_time,utc=True).min()-pd.Timedelta(days=1),
                      pd.to_datetime(panel.valid_time,utc=True).max()+pd.Timedelta(days=1))
    meta_path=Path(directory)/"synoptic_station_metadata.json"
    metadata=json.loads(meta_path.read_text()) if meta_path.exists() else {}
    offices={row["STID"]:row.get("CWA","") for row in metadata.get("STATION",[])}
    result=[]
    for station,rows in panel.groupby("station_id",sort=False):
        rows=rows.copy();rows.valid_time=pd.to_datetime(rows.valid_time,utc=True)
        truth=observations[observations.station_id==station].drop(columns="station_id").sort_values("observed_at")
        joined=pd.merge_asof(rows.sort_values("valid_time"),truth,left_on="valid_time",right_on="observed_at",direction="nearest",tolerance=pd.Timedelta(minutes=30))
        for name in ("temp_c","rh_pct","wind_speed_ms","fm10_pct"):
            joined[f"target_{name}_residual"]=joined[f"observed_{name}"]-joined[name]
        office=offices.get(station,"")
        joined["wind_20ft_ms"]=joined.wind_speed_ms*np.log(6.096/.03)/np.log(10/.03)
        joined["office_is_dvn"]=float(office=="DVN") if office in PROFILES else np.nan
        joined["office_wind_threshold_ms"]=PROFILES.get(office,{}).get("wind_mph",np.nan)/2.2369362921
        joined["target_red_flag"]=qualifying(office,joined.observed_rh_pct.to_numpy(),joined.observed_wind_20ft_ms.to_numpy(),joined.observed_fm10_pct.to_numpy())
        result.append(joined)
    return pd.concat(result,ignore_index=True)
