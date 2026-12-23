"""Period ordering: chronological, never alphabetical."""

import numpy as np
import pandas as pd

from src.data.cleaning import add_event_periods, period_order


def _labeled(two_events):
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", "2025-06-01", freq="D")})
    df["usage_kwh"] = 20.0
    return add_event_periods(df, two_events)


def test_period_order_is_chronological(two_events):
    df = _labeled(two_events)
    assert period_order(df) == ["Baseline", "After Heat Pump", "After HP Water Heater"]
    # The old code sorted labels alphabetically, which put Baseline last.
    assert sorted(df["period"].unique())[-1] == "Baseline"


def test_period_order_ignores_row_order(two_events):
    df = _labeled(two_events).sample(frac=1.0, random_state=0)
    assert period_order(df)[0] == "Baseline"


def test_period_order_empty():
    assert period_order(pd.DataFrame(columns=["date", "period"])) == []


def test_full_model_receives_chronological_periods(two_events, monkeypatch):
    """_run_full_model must hand periods to the model Baseline-first."""
    import app.pages.modeling as modeling

    captured = {}

    def fake_build(self, temp_obs, usage_obs, setpoint=60.0, period_names=None):
        captured["period_names"] = period_names
        self.period_names = period_names

    monkeypatch.setattr(modeling.FullTemperatureModel, "build", fake_build)
    monkeypatch.setattr(modeling.FullTemperatureModel, "sample", lambda self, **kw: None)
    monkeypatch.setattr(modeling.FullTemperatureModel, "get_parameter_estimates", lambda self: {})

    df = _labeled(two_events)
    df["temp_f"] = np.linspace(30, 80, len(df)).round(1)
    result = modeling._run_full_model(df, 60, 100, 1)
    assert captured["period_names"] == ["Baseline", "After Heat Pump", "After HP Water Heater"]
    assert result["periods"][0] == "Baseline"
