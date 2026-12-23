"""Tests for cost analysis functions."""

import pytest
import pandas as pd

from src.analysis.cost import (
    compute_electricity_rate,
    estimate_annual_savings,
    compute_roi_payback,
    compute_cumulative_savings,
)


def test_compute_electricity_rate():
    df = pd.DataFrame({
        "usage_kwh": [0.52, 0.52, 0.54],
        "cost": [0.08, 0.08, 0.08],
    })
    rate = compute_electricity_rate(df)
    assert abs(rate - 0.08 * 3 / (0.52 + 0.52 + 0.54)) < 0.001


def test_estimate_annual_savings():
    before = {"mean_daily_kwh": 34.9}
    after = {"mean_daily_kwh": 28.5}
    result = estimate_annual_savings(before, after, rate_per_kwh=0.154)

    assert result["daily_kwh_saved"] > 0
    assert abs(result["daily_kwh_saved"] - 6.4) < 0.1
    assert result["annual_kwh_saved"] > 2000
    assert result["annual_cost_saved"] > 0


def test_compute_roi_payback():
    result = compute_roi_payback(equipment_cost=15000, annual_savings=500)

    assert result["simple_payback_years"] == 30.0
    assert result["monthly_savings"] > 0
    assert result["total_savings_10yr"] == 500 * 10 - 15000


def test_compute_roi_no_savings():
    result = compute_roi_payback(equipment_cost=15000, annual_savings=0)
    assert result["simple_payback_years"] == float("inf")


def test_compute_cumulative_savings():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-11-05", "2024-11-06", "2024-11-07", "2024-11-08"]),
        "daily_cost": [6.0, 4.0, 3.5, 4.5],
    })
    result = compute_cumulative_savings(
        df, event_date=pd.Timestamp("2024-11-06"), baseline_daily_cost=6.0
    )

    assert len(result) == 3  # only after event date
    assert result["daily_saving"].iloc[0] == 2.0  # 6.0 - 4.0
    assert result["cumulative_saving"].iloc[2] == 2.0 + 2.5 + 1.5  # sum of savings


class TestPerEventRoi:
    """Each install is credited only with its own step change."""

    def test_per_event_roi_credits_each_install_separately(self):
        from datetime import date

        from src.analysis.cost import compute_per_event_roi
        from src.data.schemas import EquipmentEvent

        events = [
            EquipmentEvent("heat_pump", "Heat Pump", date(2024, 11, 6), equipment_cost=17000.0),
            EquipmentEvent("water_heater", "Water Heater", date(2025, 8, 28), equipment_cost=4200.0),
        ]
        periods = ["Baseline", "After Heat Pump", "After Water Heater"]
        annual = {"Baseline": 11000.0, "After Heat Pump": 6500.0, "After Water Heater": 5000.0}
        rows = {r["install"]: r for r in compute_per_event_roi(periods, events, annual, 0.20)}

        assert rows["Heat Pump"]["annual_kwh_saved"] == pytest.approx(4500.0)
        assert rows["Heat Pump"]["payback_years"] == pytest.approx(17000 / 900)
        assert rows["Water Heater"]["annual_kwh_saved"] == pytest.approx(1500.0)
        assert rows["Water Heater"]["payback_years"] == pytest.approx(4200 / 300)
        assert rows["All installs"]["net_cost"] == pytest.approx(21200.0)
        assert rows["All installs"]["annual_kwh_saved"] == pytest.approx(6000.0)

    def test_per_event_roi_without_costs(self):
        from datetime import date

        from src.analysis.cost import compute_per_event_roi
        from src.data.schemas import EquipmentEvent

        events = [EquipmentEvent("hp", "Heat Pump", date(2024, 11, 6))]
        rows = compute_per_event_roi(
            ["Baseline", "After Heat Pump"], events, {"Baseline": 10.0, "After Heat Pump": 5.0}, 0.2
        )
        assert rows[0]["net_cost"] is None and rows[0]["payback_years"] is None
