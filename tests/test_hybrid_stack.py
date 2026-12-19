import numpy as np
import pandas as pd
from fire_weather_hybrid.train import stack
from fire_weather_hybrid.contracts import FEATURES
from fire_weather_hybrid.runtime import Predictor
from fire_weather_hybrid.corrections import apply


def test_later_labels_do_not_change_fitted_stack_or_its_oof_inputs(tmp_path):
    n=160;times=pd.date_range("2025-01-01",periods=n,freq="D",tz="UTC")
    raw=np.ones((n,len(FEATURES)),"float32")
    raw[:,FEATURES.index("temp_c")]=20
    raw[:,FEATURES.index("rh_pct")]=30
    frame=pd.DataFrame({"issued_at":times,"valid_time":times+pd.Timedelta(hours=1),
        "target_temp_c_residual":np.sin(np.arange(n)/10),"target_ros_m_min":np.arange(n)/100,"target_intensity_kw_m":np.arange(n)})
    fitting=np.arange(n)<120
    first=tmp_path/"a";first.mkdir()
    models,x,eligible,oof=stack(frame,raw,fitting,rounds=2,seed=42,directory=first)
    later=frame.copy();later.loc[~fitting,["target_temp_c_residual","target_ros_m_min","target_intensity_kw_m"]]=100000
    second=tmp_path/"b";second.mkdir()
    other,y,other_eligible,other_oof=stack(later,raw,fitting,rounds=2,seed=42,directory=second)
    assert eligible.any()
    np.testing.assert_allclose(x,y,equal_nan=True)
    np.testing.assert_array_equal(eligible,other_eligible)
    for name in models:np.testing.assert_allclose(models[name].predict(raw),other[name].predict(raw))
    for name in oof:np.testing.assert_allclose(oof[name],other_oof[name],equal_nan=True)


def test_staging_weather_once_matches_runtime_stack_and_fuel_follows_weather():
    class Bundle:
        models={name:None for name in ("temp_c_residual","rh_pct_residual","wind_speed_ms_residual","fm10_pct_residual","ros_m_min","intensity_kw_m")}
        scale={"version":"unused"}
        def predict(self,x,tasks):
            if "fm10_pct_residual" in tasks:np.testing.assert_allclose(x[:,FEATURES.index("temp_c")],22)
            if "ros_m_min" in tasks:
                np.testing.assert_allclose(x[:,FEATURES.index("temp_c")],22)
                np.testing.assert_allclose(x[:,FEATURES.index("fm10_pct")],13)
            values={"temp_c_residual":2,"rh_pct_residual":4,"wind_speed_ms_residual":1,"fm10_pct_residual":3,"ros_m_min":1,"intensity_kw_m":10}
            return {name:np.full(len(x),values[name],"float32") for name in tasks if name in values}
    from fire_weather_hybrid.risk import fit_scale
    bundle=Bundle();bundle.scale=fit_scale(np.arange(100),np.arange(100)**2)
    predictor=Predictor.__new__(Predictor);predictor.bundle=bundle;predictor.spatial=lambda fields:np.zeros((2,2,2),"float32")
    fields={"temp_c":np.full((2,2),20.),"rh_pct":np.full((2,2),30.),"wind_speed_ms":np.full((2,2),4.),
        "fm10_pct":np.full((2,2),10.),"burnable_fraction":np.ones((2,2))}
    naive=predictor.predict_hour(fields,"2026-11-06T18:00Z","2026-11-06T12:00Z")
    staged=apply(fields,{"temp_c_residual":np.full(4,2),"rh_pct_residual":np.full(4,4),"wind_speed_ms_residual":np.full(4,1)},fuel=False)
    staged["weather_bias_applied"]=np.ones((2,2))
    result=predictor.predict_hour(staged,"2026-11-06T18:00Z","2026-11-06T12:00Z")
    for name in ("temp_c","rh_pct","wind_speed_ms","fm10_pct","ros_m_min","danger_category"):
        np.testing.assert_allclose(naive[name],result[name])
