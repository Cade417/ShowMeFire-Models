from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
import pytest
from fire_weather_hybrid.fuel_state import FuelState,native

LIB=Path(__file__).resolve().parents[1]/"data/fire_weather_hybrid/native"


@pytest.fixture
def engine():
    if not list(LIB.glob("_smf_nfdrs*")): pytest.skip("build the official native binding first")
    return native(LIB)


def test_native_batch_agrees_with_independent_single_cell_updates(engine):
    initial=np.array([[12,15],[13,16],[14,17],[15,18]],float)
    batch=engine.FuelGrid(initial)
    singles=[engine.FuelGrid(initial[:,i:i+1]) for i in range(2)]
    for hour in range(6):
        fields=[np.array([25.,20.]),np.array([25.,60.]),np.array([400.,50.]),np.array([0.,2. if hour==2 else 0.])]
        actual=batch.update(*fields)
        expected=np.column_stack([single.update(*[value[i:i+1] for value in fields])[:,0] for i,single in enumerate(singles)])
        np.testing.assert_allclose(actual,expected,atol=1e-5)


def test_four_class_checkpoint_restart_and_missing_rain(engine,tmp_path):
    start=datetime(2026,11,6,tzinfo=timezone.utc)
    mask=np.array([[True,False],[True,True]])
    state=FuelState(mask,np.full((4,3),20.),start,library=LIB)
    weather={"temp_c":25.,"rh_pct":30.,"solar_wm2":400.,"precip_mm":0.}
    state.advance(start+timedelta(hours=1),weather)
    saved=state.save(tmp_path)
    restored=FuelState.load(saved,mask,library=LIB,as_of=state.time)
    a=state.advance(start+timedelta(hours=2),weather)
    b=restored.advance(start+timedelta(hours=2),weather)
    for name in a:np.testing.assert_allclose(a[name],b[name],atol=.001,equal_nan=True)
    old_time=state.time
    with pytest.raises(ValueError,match="missing"):
        state.advance(start+timedelta(hours=3),{**weather,"precip_mm":np.nan})
    assert state.time==old_time
    with pytest.raises(ValueError,match="future"):
        FuelState.load(saved,mask,library=LIB,as_of=start)
