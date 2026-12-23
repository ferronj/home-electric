"""Synthetic house with known parameters, generated from the model's own equations."""

import numpy as np
import pandas as pd

TRUTH = {
    "tau": 58.0,
    "base": {"Baseline": 14.0, "After Heat Pump": 14.0, "After Water Heater": 10.0},
    "k_heat": {"Baseline": 2.2, "After Heat Pump": 0.7, "After Water Heater": 0.7},
    "k_cool": {"Baseline": 0.6, "After Heat Pump": 0.5, "After Water Heater": 0.5},
    "sigma": 3.0,
    "nu": 6.0,
}
HP_DATE, WH_DATE = "2024-11-06", "2025-08-28"


def synthetic_house(start="2024-01-01", end="2025-12-31", seed=0):
    """Return (daily_df, hourly_df) with usage generated from hourly degree-days."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    doy = dates.dayofyear.to_numpy()
    daily_mean = 54 - 14 * np.cos(2 * np.pi * (doy - 15) / 365) + rng.normal(0, 5, len(dates))
    hours = np.arange(24)
    swing = 8 * np.sin(2 * np.pi * (hours - 9) / 24)  # warmest mid-afternoon
    temps = daily_mean[:, None] + swing[None, :] + rng.normal(0, 1, (len(dates), 24))

    period = np.where(dates < HP_DATE, "Baseline",
                      np.where(dates < WH_DATE, "After Heat Pump", "After Water Heater"))
    tau = TRUTH["tau"]
    hdd = np.maximum(tau - temps, 0).mean(axis=1)
    cdd = np.maximum(temps - tau, 0).mean(axis=1)
    base = np.array([TRUTH["base"][p] for p in period])
    kh = np.array([TRUTH["k_heat"][p] for p in period])
    kc = np.array([TRUTH["k_cool"][p] for p in period])
    mu = base + kh * hdd + kc * cdd
    scale = TRUTH["sigma"] * np.sqrt(mu / mu.mean())
    usage = mu + scale * rng.standard_t(TRUTH["nu"], len(dates))

    daily = pd.DataFrame({
        "date": dates,
        "usage_kwh": usage,
        "daily_cost": usage * 0.157,
        "temp_f": temps.mean(axis=1),
        "period": period,
    })
    hourly = pd.DataFrame({
        "time": (dates.values[:, None] + (hours * np.timedelta64(1, "h"))[None, :]).ravel(),
        "temp_f": temps.ravel(),
    })
    return daily, hourly
