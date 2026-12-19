import json
import numpy as np
import pandas as pd
import pytest
from fire_weather_hybrid.observations import load
from fire_weather_hybrid.corrections import matrix,apply
from fire_weather_hybrid.contracts import FEATURES


def test_mixed_archive_units_are_explicit_and_ambiguous_labels_excluded(tmp_path):
    def write(day,units):
        body={"STATION":[{"STID":"TEST","MNET_ID":2,"OBSERVATIONS":{"date_time":[f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00:00Z"],
            "air_temp_set_1":[68],"relative_humidity_set_1":[30],"wind_speed_set_1":[10],"fuel_moisture_set_1":[8]}}]}
        if units:body["UNITS"]=units
        (tmp_path/f"raw_data_{day}.json").write_text(json.dumps(body))
    write("20261101",{"air_temp":"Fahrenheit","wind_speed":"knots","fuel_moisture":"%"})
    write("20261102",{"air_temp":"Celsius","wind_speed":"m/s","fuel_moisture":"gm"})
    write("20261103",None)
    result=load(tmp_path,{"TEST"},pd.Timestamp("2026-11-01"),pd.Timestamp("2026-11-03"))
    assert result.iloc[0].observed_temp_c==20
    assert result.iloc[0].observed_wind_20ft_ms==pytest.approx(5.144444444)
    assert result.iloc[0].observed_fm10_pct==8
    assert result.iloc[1].observed_fm10_pct==8  # Synoptic "gm" verified identical to percent
    assert np.isnan(result.iloc[2].observed_temp_c)
    assert np.isnan(result.iloc[2].observed_wind_speed_ms)


def test_bounded_corrections_keep_training_and_serving_transform_identical():
    raw=np.ones((3,len(FEATURES)),"float32")
    raw[:,FEATURES.index("temp_c")]=20
    raw[:,FEATURES.index("rh_pct")]=30
    residuals={"temp_c_residual":np.array([100,2,-100]),"rh_pct_residual":np.array([-100,10,100]),"wind_speed_ms_residual":np.array([-100,3,100])}
    actual=matrix(raw,residuals)
    fields=apply({name:raw[:,i] for i,name in enumerate(FEATURES)},residuals)
    np.testing.assert_allclose(actual,np.column_stack([fields[name] for name in FEATURES]))
    assert actual[:,FEATURES.index("temp_c")].tolist()==[28,22,12]
    assert np.all(actual[:,FEATURES.index("wind_speed_ms")]>=0)
