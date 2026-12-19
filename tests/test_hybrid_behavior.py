import math

import numpy as np
import pytest

from fire_weather_hybrid.behavior import surface_fire, wind_from_degrees, aspect_degrees

MISSOURI_CODES = [101, 102, 103, 122, 161, 182, 185, 186, 188, 189, 1, 2, 3, 8, 9, 145, 165]


def _reference(code, fm1, fm10, fm100, herb, woody, wind_ms, wind_from, slope_deg, aspect, cc, ch_m):
    """pyretechnics called with its documented units: wind in m/min, moisture order
    (1h, 10h, 100h, dead herbaceous, live herbaceous, live woody)."""
    from pyretechnics.fuel_models import get_fuel_model, moisturize
    from pyretechnics.surface_fire import (calc_midflame_wind_speed, calc_surface_fire_behavior_max,
                                           calc_surface_fire_behavior_no_wind_no_slope)
    model = moisturize(get_fuel_model(code), (fm1/100, fm10/100, fm100/100, fm1/100, herb/100, woody/100))
    smin = calc_surface_fire_behavior_no_wind_no_slope(model)
    if smin["base_spread_rate"] <= 0:
        return 0., 0., 0.
    mid = calc_midflame_wind_speed(wind_ms*60., model["delta"], ch_m*3.281, cc/100.)
    out = calc_surface_fire_behavior_max(smin, mid, wind_from, math.tan(math.radians(slope_deg)), aspect)
    return out["max_spread_rate"], out["max_fireline_intensity"], out["max_flame_length"]


def test_matches_pyretechnics_cell_by_cell():
    pytest.importorskip("pyretechnics")
    rng = np.random.default_rng(7)
    n = 600
    code = rng.choice(MISSOURI_CODES, n)
    fm1, fm10, fm100 = rng.uniform(3, 30, n), rng.uniform(4, 32, n), rng.uniform(6, 35, n)
    herb, woody = rng.uniform(30, 150, n), rng.uniform(60, 180, n)
    wind, wfrom = rng.uniform(0, 15, n), rng.uniform(0, 360, n)
    slope, aspect = rng.uniform(0, 35, n), rng.uniform(0, 360, n)
    # Real canopy only: the trace-canopy guard (tested below) is a documented deviation from pyretechnics.
    cc = np.where(rng.random(n) < .5, 0, rng.uniform(40, 90, n)); ch = np.where(cc > 0, rng.uniform(8, 30, n), 0)
    got = surface_fire(code, fm1, fm10, fm100, herb, woody, wind, wfrom, slope, aspect, cc, ch)
    for i in range(n):
        ref = _reference(int(code[i]), fm1[i], fm10[i], fm100[i], herb[i], woody[i], wind[i], wfrom[i], slope[i], aspect[i], cc[i], ch[i])
        for name, expected in zip(("ros_m_min", "intensity_kw_m", "flame_length_m"), ref):
            assert got[name][i] == pytest.approx(expected, rel=2e-3, abs=1e-6), (name, int(code[i]), i)


def test_non_burnable_is_nan_and_too_wet_is_zero():
    out = surface_fire([93, 189], 40, 40, 40, 30, 60, 3, 180, 0, 0, 0, 0)
    assert np.isnan(out["ros_m_min"][0]) and out["ros_m_min"][1] == 0 and out["flame_length_m"][1] == 0


def test_more_wind_and_drier_fuel_burn_harder():
    calm = surface_fire([102], 8, 9, 10, 30, 60, 1, 180, 0, 0, 0, 0)
    windy = surface_fire([102], 8, 9, 10, 30, 60, 8, 180, 0, 0, 0, 0)
    wet = surface_fire([102], 20, 21, 22, 30, 60, 8, 180, 0, 0, 0, 0)
    assert windy["ros_m_min"][0] > calm["ros_m_min"][0] > 0
    assert wet["flame_length_m"][0] < windy["flame_length_m"][0]


def test_direction_helpers():
    assert wind_from_degrees(0, -5) == pytest.approx(0.)     # southward-blowing wind comes from north
    assert wind_from_degrees(-5, 0) == pytest.approx(90.)    # westward-blowing wind comes from east
    assert aspect_degrees(1, 0) == pytest.approx(90.)


def test_trace_canopy_does_not_inflate_wind():
    open_ground = surface_fire([106], 6, 7, 8, 30, 60, 3, 180, 0, 0, 0, 0)
    trace = surface_fire([106], 6, 7, 8, 30, 60, 3, 180, 0, 0, 0.3, 0.01)   # 1 km average of open land
    forest = surface_fire([106], 6, 7, 8, 30, 60, 3, 180, 0, 0, 70, 20)
    assert trace["ros_m_min"][0] == pytest.approx(open_ground["ros_m_min"][0])
    assert forest["ros_m_min"][0] < open_ground["ros_m_min"][0]
