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


def test_model_inputs_use_chronological_periods(two_events):
    """The energy model indexes periods Baseline-first, whatever the row order."""
    from src.models.signature import prepare_inputs

    df = _labeled(two_events)
    df["temp_f"] = np.linspace(30, 80, len(df)).round(1)
    inputs = prepare_inputs(df.sample(frac=1.0, random_state=1))
    assert inputs.periods == ["Baseline", "After Heat Pump", "After HP Water Heater"]
    assert inputs.period_idx[0] == 0 and inputs.period_idx[-1] == 2
