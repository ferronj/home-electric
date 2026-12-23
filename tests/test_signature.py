"""Numpy side of the energy model: inputs, degree-day tables, predictions."""

import numpy as np
import pytest

from src.models.signature import (
    TAU_GRID,
    degree_day_tables,
    diurnal_profile,
    expected_usage,
    prepare_inputs,
)
from tests.synthetic import synthetic_house


def test_prepare_inputs_hourly_alignment():
    daily, hourly = synthetic_house(end="2024-03-31")
    inputs = prepare_inputs(daily, hourly)
    assert inputs.temps.shape == (len(daily), 24)
    assert inputs.hourly
    np.testing.assert_allclose(inputs.temps.mean(axis=1), daily["temp_f"].to_numpy())


def test_prepare_inputs_falls_back_to_daily_when_hours_missing():
    daily, hourly = synthetic_house(end="2024-03-31")
    hourly = hourly.iloc[30:]  # first day loses hours
    inputs = prepare_inputs(daily, hourly)
    assert inputs.temps.shape == (len(daily), 1)
    assert not inputs.hourly


def test_prepare_inputs_without_period_column():
    daily, _ = synthetic_house(end="2024-02-01")
    inputs = prepare_inputs(daily.drop(columns="period"))
    assert inputs.periods == ["Baseline"]


def test_degree_day_tables_match_direct_computation():
    rng = np.random.default_rng(0)
    temps = rng.normal(55, 12, size=(10, 24))
    hdd, cdd = degree_day_tables(temps)
    j = np.searchsorted(TAU_GRID, 61.0)
    np.testing.assert_allclose(hdd[:, j], np.maximum(61.0 - temps, 0).mean(axis=1))
    np.testing.assert_allclose(cdd[:, j], np.maximum(temps - 61.0, 0).mean(axis=1))


def test_expected_usage_counterfactual_period():
    temps = np.array([[50.0], [70.0]])
    draws = {
        "tau": np.array([60.0]),
        "base": np.array([[10.0, 8.0]]),
        "k_heat": np.array([[2.0, 1.0]]),
        "k_cool": np.array([[0.5, 0.5]]),
    }
    np.testing.assert_allclose(expected_usage(draws, temps, np.array([0, 1])), [[30.0, 13.0]])
    np.testing.assert_allclose(expected_usage(draws, temps, 0), [[30.0, 15.0]])


def test_diurnal_profile_zero_for_daily_inputs():
    daily, _ = synthetic_house(end="2024-01-10")
    assert diurnal_profile(prepare_inputs(daily)) == pytest.approx(np.zeros(1))
