"""Tests for Open-Meteo temperature API client."""

from datetime import date
from unittest.mock import patch, MagicMock

import pandas as pd

from src.data.temperature_api import _parse_response, get_missing_temperature_dates


def test_parse_response():
    data = {
        "daily": {
            "time": ["2024-01-12", "2024-01-13"],
            "temperature_2m_mean": [-1.98, -11.64],
        }
    }
    df = _parse_response(data)

    assert len(df) == 2
    assert list(df.columns) == ["date", "temp_c", "temp_f"]
    assert df["temp_c"].iloc[0] == -1.98
    assert abs(df["temp_f"].iloc[0] - 28.436) < 0.01


def test_get_missing_temperature_dates():
    usage_df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-12", "2024-01-13"]),
    })
    temp_df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-12", "2024-01-13"]),
        "temp_c": [5.0, 6.0],
    })

    ranges = get_missing_temperature_dates(temp_df, usage_df)

    assert len(ranges) == 1
    assert ranges[0] == (date(2024, 1, 10), date(2024, 1, 11))


def test_get_missing_temperature_dates_no_gaps():
    usage_df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-12", "2024-01-13"]),
    })
    temp_df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-12", "2024-01-13"]),
        "temp_c": [5.0, 6.0],
    })

    ranges = get_missing_temperature_dates(temp_df, usage_df)
    assert len(ranges) == 0


def test_get_missing_with_nan_temp():
    usage_df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-12", "2024-01-13"]),
    })
    temp_df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-12", "2024-01-13"]),
        "temp_c": [5.0, float("nan")],  # NaN counts as missing
    })

    ranges = get_missing_temperature_dates(temp_df, usage_df)
    assert len(ranges) == 1
    assert ranges[0] == (date(2024, 1, 13), date(2024, 1, 13))


def test_parse_hourly_and_daily_mean():
    from src.data.temperature_api import _parse_hourly, daily_from_hourly

    data = {"hourly": {
        "time": ["2024-01-12T00:00", "2024-01-12T12:00", "2024-01-13T00:00"],
        "temperature_2m": [0.0, 10.0, None],
    }}
    hourly = _parse_hourly(data)
    assert list(hourly.columns) == ["time", "temp_c", "temp_f"]
    assert hourly["temp_f"].iloc[1] == 50.0
    daily = daily_from_hourly(hourly)
    assert len(daily) == 1  # the all-missing day drops out
    assert daily["temp_c"].iloc[0] == 5.0


def test_fetch_hourly_uses_archive_for_old_dates():
    from src.data.temperature_api import fetch_hourly_temperature

    resp = MagicMock()
    resp.json.return_value = {"hourly": {
        "time": [f"2020-06-01T{h:02d}:00" for h in range(24)],
        "temperature_2m": [15.0] * 24,
    }}
    with patch("src.data.temperature_api.requests.get", return_value=resp) as get:
        out = fetch_hourly_temperature(45.5, -122.7, date(2020, 6, 1), date(2020, 6, 1))
    assert get.call_count == 1
    assert get.call_args.kwargs["params"]["hourly"] == "temperature_2m"
    assert len(out) == 24
