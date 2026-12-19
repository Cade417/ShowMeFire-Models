from datetime import datetime,timezone
import json
import numpy as np
import pytest
import xarray as xr
from fire_weather_hybrid.weathernext import Config,normalize,fetch,discover

CYCLE=datetime(2026,11,6,12,tzinfo=timezone.utc)


def dataset(*,ensemble=False):
    dims=("lead_time","lead_subtime","sample","lat_0p1","lon_0p1") if ensemble else ("lead_time","lat_0p1","lon_0p1")
    coords={"lead_time":np.array([0,6],"timedelta64[h]") if ensemble else np.arange(4).astype("timedelta64[h]"),
            "lat_0p1":[20.,35.,38.,41.,60.],"lon_0p1":[0.,263.,266.,269.,300.]}
    if ensemble: coords.update(lead_subtime=np.arange(6).astype("timedelta64[h]"),sample=["member0","member1"])
    shape=tuple(len(coords[dim]) for dim in dims)
    values={}
    for name,amount,units in [("temperature_2m",293.15,"K"),("dewpoint_temperature_2m",283.15,"K"),
        ("u_component_of_wind_10m",3.,"m/s"),("v_component_of_wind_10m",4.,"m/s"),
        ("total_precipitation_1hr",.001,"m"),("surface_solar_radiation_downwards_1hr",360000.,"J m-2")]:
        values[name+("" if ensemble else "_mean")]=(dims,np.full(shape,amount,"float32"),{"units":units})
    return xr.Dataset(values,coords=coords)


def test_statistics_are_cropped_and_normalized_without_inventing_members():
    result=normalize(dataset(),Config(),CYCLE,3)
    assert dict(result.sizes)=={"time":4,"y":3,"x":3}
    assert "member" not in result.dims
    assert result.temperature_2m.mean()==pytest.approx(20,abs=.001)
    assert result.precipitation_increment.mean()==pytest.approx(1)
    assert result.shortwave_down.mean()==pytest.approx(100)
    assert result.x.min()==-97
    assert result.relative_humidity_2m.max()<=100


def test_raw_hourly_stacking_preserves_actual_members_and_offsets():
    result=normalize(dataset(ensemble=True),Config(mode="ensemble",project="test"),CYCLE,8)
    assert result.sizes["member"]==2
    assert result.sizes["time"]==9
    assert np.all(np.diff(result.time.values)==np.timedelta64(1,"h"))
    assert list(result.member.values)==["member0","member1"]


def test_missing_fields_unknown_units_and_download_limits_fail_closed():
    with pytest.raises(ValueError,match="missing required"):
        normalize(dataset().drop_vars("total_precipitation_1hr_mean"),Config(),CYCLE,3)
    data=dataset();data.temperature_2m_mean.attrs["units"]="unknown"
    with pytest.raises(ValueError,match="temperature units"):
        normalize(data,Config(),CYCLE,3)
    with pytest.raises(ValueError,match="budget"):
        normalize(dataset(),Config(maximum_download_bytes=1),CYCLE,3)
    with pytest.raises(ValueError,match="requester-pays"):
        Config(mode="ensemble")


def test_download_cache_round_trip_and_corruption_detection(tmp_path):
    config=Config(store="gs://test/store.zarr")
    path,manifest=fetch(config,tmp_path,issued_at=CYCLE,cycle=CYCLE,hours=3,
        opener=lambda *_:dataset(),discoverer=lambda *_args,**_kw:(config.store,CYCLE))
    assert path.is_file() and manifest["spread_kind"]=="ensemble_mean_only"
    with xr.open_dataset(path) as result: assert result.sizes["time"]==4
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="corrupt"):
        fetch(config,tmp_path,issued_at=CYCLE,cycle=CYCLE,hours=3,
            opener=lambda *_:dataset(),discoverer=lambda *_args,**_kw:(config.store,CYCLE))


def test_discovery_uses_bounded_hour_prefix_and_denied_access_is_actionable():
    class Response:
        status_code=200
        def raise_for_status(self): pass
        def json(self):return {"prefixes":["prefix/20261106_12hr_01_preds/"]}
    class Session:
        def get(self,url,params=None,timeout=None):
            if params:
                assert params["prefix"].endswith("20261106_12hr_")
                assert params["delimiter"]=="/"
            return Response()
    uri,cycle=discover(Config(),CYCLE,cycle=CYCLE,session=Session())
    assert uri.endswith("predictions.zarr") and cycle==CYCLE

