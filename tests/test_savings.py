"""Normal-year degree-days, per-install savings and counterfactuals."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.analysis.savings import (
    DAYS_PER_YEAR,
    counterfactual_savings,
    format_savings_table,
    normal_year,
    per_install_savings,
)
from src.data.schemas import EquipmentEvent
from src.models.signature import prepare_inputs

EVENTS = [
    EquipmentEvent("heat_pump", "Heat Pump", date(2024, 11, 6), equipment_cost=17000.0),
    EquipmentEvent("water_heater", "Water Heater", date(2025, 8, 28), equipment_cost=4200.0),
]
PERIODS = ["Baseline", "After Heat Pump", "After Water Heater"]


def _constant_year(temp_f=50.0, years=(2020, 2021)):
    times = pd.date_range(f"{years[0]}-01-01", f"{years[-1]}-12-31 23:00", freq="h")
    return pd.DataFrame({"time": times, "temp_f": temp_f})


def test_normal_year_constant_temperature():
    year = normal_year(_constant_year(50.0))
    hdd, cdd = year.at(np.array([60.0, 45.0]))
    assert hdd[0] == pytest.approx(10.0 * DAYS_PER_YEAR)
    assert hdd[1] == pytest.approx(0.0)
    assert cdd[1] == pytest.approx(5.0 * DAYS_PER_YEAR)
    assert year.label == "2020–2021"


def test_normal_year_scales_partial_coverage():
    times = pd.date_range("2024-01-01", periods=100 * 24, freq="h")
    year = normal_year(pd.DataFrame({"time": times, "temp_f": 50.0}))
    assert year.at(np.array([60.0]))[0][0] == pytest.approx(10.0 * DAYS_PER_YEAR)


def _draws(n=200, spread=0.0, seed=0):
    rng = np.random.default_rng(seed)
    ones = np.ones(n)
    return {
        "tau": 60.0 * ones,
        "base": np.column_stack([14 * ones, 14 * ones, 10 * ones]),
        "k_heat": np.column_stack([2.2 + spread * rng.normal(size=n), 0.7 * ones, 0.7 * ones]),
        "k_cool": np.zeros((n, 3)),
    }


def test_per_install_savings_known_values():
    year = normal_year(_constant_year(50.0))  # 10 HDD/day at tau 60
    table = per_install_savings(_draws(), PERIODS, EVENTS, year, rate_per_kwh=0.2)
    rows = table.set_index("install")
    hp_kwh = (2.2 - 0.7) * 10 * DAYS_PER_YEAR
    wh_kwh = 4.0 * DAYS_PER_YEAR
    assert rows.loc["Heat Pump", "kwh_per_year"] == pytest.approx(hp_kwh)
    assert rows.loc["Water Heater", "kwh_per_year"] == pytest.approx(wh_kwh)
    assert rows.loc["Heat Pump", "payback_years"] == pytest.approx(17000 / (hp_kwh * 0.2))
    assert rows.loc["All installs", "net_cost"] == pytest.approx(21200.0)
    assert rows.loc["All installs", "kwh_per_year"] == pytest.approx(hp_kwh + wh_kwh)
    assert rows.loc["Heat Pump", "p_saves"] == 1.0


def test_per_install_savings_has_ranges_and_never_payback():
    year = normal_year(_constant_year(50.0))
    draws = _draws(n=2000, spread=1.5, seed=1)  # some draws make the heat pump worse
    rows = per_install_savings(draws, PERIODS, EVENTS, year, 0.2).set_index("install")
    hp = rows.loc["Heat Pump"]
    assert hp["kwh_low"] < hp["kwh_per_year"] < hp["kwh_high"]
    assert 0 < hp["p_saves"] < 1
    assert np.isinf(hp["payback_high"])
    formatted = format_savings_table(rows.reset_index())
    assert "Payback (yr)" in formatted.columns


def test_counterfactual_savings_matches_hand_calculation():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    daily = pd.DataFrame({
        "date": dates,
        "usage_kwh": [34.0, 34.0, 21.0, 21.0],
        "temp_f": 50.0,
        "period": ["Baseline", "Baseline", "After Heat Pump", "After Heat Pump"],
    })
    inputs = prepare_inputs(daily)
    draws = {k: v[:, :2] if v.ndim == 2 else v for k, v in _draws(n=10).items()}
    cf = counterfactual_savings(draws, inputs, rate_per_kwh=0.2)
    # Baseline house would use 14 + 2.2*10 = 36 kWh; metered 21 -> 15 kWh/day saved.
    np.testing.assert_allclose(cf["cum_usd"], [3.0, 6.0])
