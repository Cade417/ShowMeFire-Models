from datetime import date, datetime, timezone
import json
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from fire_weather_hybrid.contracts import GRID, Grid, day_hours, feature_matrix, FEATURES
from fire_weather_hybrid.criteria import qualifying, any_hour
from fire_weather_hybrid.moisture import equilibrium, step
from fire_weather_hybrid.regrid import remap, increments
from fire_weather_hybrid.risk import fit_scale, categories
from fire_weather_hybrid.sources import blend, validate_availability
from fire_weather_hybrid.splits import partitions


def test_grid_subdivides_existing_extent_and_point_edges():
    assert GRID.width == 267*3 and GRID.height == 264*3
    assert GRID.x[0] == 150500 and GRID.y[0] == 4646500
    from pyproj import Transformer
    to_geo = Transformer.from_crs(GRID.crs, "EPSG:4326", always_xy=True)
    lon, lat = to_geo.transform(GRID.x[300], GRID.y[400])
    assert GRID.cell(lat, lon) == (400, 300)
    with pytest.raises(ValueError):
        GRID.cell(0, 0)


def test_local_day_uses_dst_aware_hours():
    assert len(day_hours(date(2026,3,8))) == 23
    assert len(day_hours(date(2026,11,1))) == 25
    assert len(day_hours(date(2026,11,1),2)) == 49


def test_rainfall_resampling_preserves_area_integral():
    target = Grid(id="test", width=4, height=4, west=0, north=4000)
    source = np.array([[1,2],[3,4]], "float32")
    out = remap(source, from_origin(0,4000,2000,2000), target.crs, kind="accumulation", grid=target)
    assert out.sum()*1000**2 == pytest.approx(source.sum()*2000**2)
    assert out[0,0] == 1
    hourly = increments(np.array([1.2, 6]), [0,6], [6,9])
    assert hourly.sum() == pytest.approx(7.2)
    with pytest.raises(ValueError, match="overlapping"):
        increments(np.array([1.,2.]), [0,1], [2,3])


def test_office_boundaries_and_joint_hourly_events():
    mph = 2.2369362921
    assert qualifying("SGF",25,20/mph,8.99) == 1
    assert qualifying("SGF",25,19.99/mph,8.99) == 0
    assert qualifying("LSX",25,15/mph,9) == 0
    assert qualifying("LSX",25,15/mph,8.99) == 1
    assert np.isnan(qualifying("DVN",20,15/mph,8))
    assert qualifying("DVN",20,15/mph,8,gfdi=41) == 1
    hourly = qualifying("SGF",[20,40],[5,12],[8,8])
    assert any_hour(hourly) == 0  # low RH and strong wind occurred at different hours
    assert np.isnan(any_hour([0,np.nan]))
    assert any_hour([1,np.nan]) == 1


def test_fuel_memory_and_missing_rain():
    assert equilibrium(20,30) == pytest.approx(6.02539, abs=.001)
    state = {f"fm{fuel}_pct": np.array([20.]) for fuel in [1,10,100,1000]}
    out = step(state,20,30,0,0)
    assert out["fm1_pct"] < out["fm10_pct"] < out["fm100_pct"] < out["fm1000_pct"]
    wet = step(state,20,30,10,0)
    assert all(wet[key] > out[key] for key in out)
    unknown = step(state,20,30,np.nan,0)
    assert all(np.isnan(value).all() for value in unknown.values())


def test_frozen_risk_scale_preserves_ties_and_missing():
    x = np.arange(100.)
    scale = fit_scale(x,x*x)
    classes = categories(x,x*x,scale)
    assert set(classes) == {0,1,2,3,4}
    assert np.all(np.diff(classes) >= 0)
    assert np.isnan(categories(np.nan,1,scale))
    assert np.isnan(categories(1,1,scale,0))
    before = json.dumps(scale)
    categories([1,2],[1,4],scale)
    assert json.dumps(scale) == before
    with pytest.raises(ValueError, match="diversity"):
        fit_scale(np.ones(50),np.ones(50))


def test_blending_does_not_count_missing_sources_as_zero():
    out,_ = blend({"hrrr":{"t":[10,np.nan]}, "rrfs":{"t":[20,20]}}, {"hrrr":.5,"rrfs":.5})
    np.testing.assert_allclose(out["t"],[15,20])
    with pytest.raises(ValueError):
        validate_availability("hrrr","2026-11-06T12:00Z","2026-11-06T14:00Z","2026-11-06T13:00Z")


def test_split_purges_overlapping_runs_and_rejects_future_information():
    issued = pd.date_range("2025-01-01", periods=150, freq="D", tz="UTC")
    frame = pd.DataFrame({"issued_at":issued,"valid_time":issued+pd.Timedelta(hours=24),"available_at":issued})
    split = partitions(frame)
    assert all(mask.any() for mask in split.values())
    assert not np.any(split["train"] & split["test"])
    assert frame.valid_time[split["train"]].max()+pd.Timedelta(hours=48) < frame.issued_at[split["calibration"]].min()
    frame.loc[0,"available_at"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match="availability"):
        partitions(frame)


def test_feature_contract_is_shared_and_timezone_required():
    matrix = feature_matrix({"temp_c":[1,2]}, "2026-11-06T18:00Z", "2026-11-06T17:00Z", (2,))
    assert matrix.shape == (2,len(FEATURES))
    assert matrix[0,FEATURES.index("lead_hour")] == 1
    with pytest.raises(ValueError,match="timezone"):
        feature_matrix({},"2026-11-06T18:00","2026-11-06T17:00Z",(1,))


def test_required_unet_preserves_odd_grid_shape_and_backpropagates():
    import torch
    from fire_weather_hybrid.unet import ResidualUNet, masked_loss
    model = ResidualUNet(9)
    prediction = model(torch.zeros(1,9,17,19))
    assert prediction.shape == (1,2,17,19)
    mask = torch.zeros_like(prediction,dtype=torch.bool)
    mask[:,:,8,8] = True
    loss = masked_loss(prediction,torch.ones_like(prediction),mask)
    loss.backward()
    assert model.head.bias.grad is not None

