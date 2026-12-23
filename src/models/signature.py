"""Energy-signature math in plain numpy: inputs, degree-day tables, predictions.

Kept free of PyMC so the dashboard can use fitted draws on machines (or Streamlit
Cloud) where PyMC isn't installed. The PyMC model lives in energy_model.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data.cleaning import period_order

CORE_VARS = ["tau", "base", "k_heat", "k_cool", "sigma", "nu"]

# Balance-point grid for degree-day lookup tables (degF). HDD and CDD are piecewise
# linear in tau, so linear interpolation on a fine grid is essentially exact and
# turns each gradient evaluation from O(days x hours) into O(days).
TAU_GRID = np.arange(40.0, 80.0 + 1e-9, 0.25)



@dataclass
class ModelInputs:
    """Aligned arrays for the model. temps has shape (n_days, H), H = 24 or 1."""

    dates: pd.DatetimeIndex
    usage: np.ndarray
    period_idx: np.ndarray
    periods: list[str]
    temps: np.ndarray

    @property
    def n_days(self) -> int:
        return len(self.usage)

    @property
    def hourly(self) -> bool:
        return self.temps.shape[1] > 1


def prepare_inputs(
    daily_df: pd.DataFrame,
    hourly_temps: pd.DataFrame | None = None,
) -> ModelInputs:
    """
    Build model inputs from the merged daily frame.

    daily_df needs date, usage_kwh, period and temp_f. hourly_temps, if given,
    needs time and temp_f; days with all 24 hours use hourly degree-days, and the
    whole input falls back to daily means if any modelled day lacks full hours.
    """
    df = daily_df.dropna(subset=["usage_kwh", "temp_f"]).copy()
    if "period" not in df.columns:
        df["period"] = "Baseline"
    df = df.sort_values("date").reset_index(drop=True)
    periods = period_order(df)
    period_idx = df["period"].map({p: i for i, p in enumerate(periods)}).to_numpy()

    temps = df[["temp_f"]].to_numpy(dtype=float)
    if hourly_temps is not None and not hourly_temps.empty:
        h = hourly_temps.dropna(subset=["temp_f"]).copy()
        h["date"] = pd.to_datetime(h["time"]).dt.normalize()
        h["hour"] = pd.to_datetime(h["time"]).dt.hour
        # DST days can have 23/25 rows; keep one reading per clock hour.
        wide = h.drop_duplicates(["date", "hour"]).pivot(
            index="date", columns="hour", values="temp_f"
        )
        wide = wide.reindex(columns=range(24))
        aligned = wide.reindex(df["date"].dt.normalize())
        if not aligned.isna().any().any():
            temps = aligned.to_numpy(dtype=float)

    return ModelInputs(
        dates=pd.DatetimeIndex(df["date"]),
        usage=df["usage_kwh"].to_numpy(dtype=float),
        period_idx=period_idx.astype(int),
        periods=periods,
        temps=temps,
    )


def degree_day_tables(temps: np.ndarray, grid: np.ndarray = TAU_GRID):
    """HDD and CDD for every day at every grid balance point: two (n_days, G) arrays."""
    diff = grid[None, None, :] - temps[:, :, None]  # (days, H, G)
    hdd = np.maximum(diff, 0.0).mean(axis=1)
    cdd = np.maximum(-diff, 0.0).mean(axis=1)
    return hdd, cdd


def thin_posterior(idata, n: int = 400, seed: int = 0) -> dict[str, np.ndarray]:
    """Flatten chains and draw up to n samples of the core parameters."""
    post = idata.posterior.stack(sample=("chain", "draw"))
    total = post.sizes["sample"]
    idx = np.random.default_rng(seed).choice(total, size=min(n, total), replace=False)
    out = {}
    for var in CORE_VARS:
        arr = post[var].values  # (period, sample) or (sample,)
        out[var] = arr[..., idx].T if arr.ndim == 2 else arr[idx]
    return out


def expected_usage(
    draws: dict[str, np.ndarray],
    temps: np.ndarray,
    period_idx: np.ndarray | int,
) -> np.ndarray:
    """
    Expected daily kWh for each draw and day: shape (n_draws, n_days).

    temps is (n_days, H). period_idx picks which period's parameters to use per
    day; pass an int to apply one period's parameters to every day
    (counterfactuals, e.g. "Baseline house under this winter's weather").
    """
    tau = draws["tau"][:, None, None]
    hdd = np.maximum(tau - temps[None], 0.0).mean(axis=2)
    cdd = np.maximum(temps[None] - tau, 0.0).mean(axis=2)
    pidx = np.broadcast_to(np.asarray(period_idx), (temps.shape[0],))
    return (
        draws["base"][:, pidx]
        + draws["k_heat"][:, pidx] * hdd
        + draws["k_cool"][:, pidx] * cdd
    )


def predictive_usage(
    draws: dict[str, np.ndarray],
    inputs: ModelInputs,
    mean_usage: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Posterior predictive daily kWh (with Student-t noise), shape (n_draws, n_days)."""
    mu = expected_usage(draws, inputs.temps, inputs.period_idx)
    mean_usage = float(np.mean(inputs.usage)) if mean_usage is None else mean_usage
    scale = draws["sigma"][:, inputs.period_idx] * np.sqrt(np.clip(mu, 1e-9, None) / mean_usage)
    rng = np.random.default_rng(seed)
    noise = rng.standard_t(draws["nu"][:, None], size=mu.shape)
    return mu + scale * noise


def diurnal_profile(inputs: ModelInputs) -> np.ndarray:
    """Average hourly deviation from the daily mean (zeros when inputs are daily)."""
    if not inputs.hourly:
        return np.zeros(1)
    return (inputs.temps - inputs.temps.mean(axis=1, keepdims=True)).mean(axis=0)


def signature_curves(
    draws: dict[str, np.ndarray],
    inputs: ModelInputs,
    temp_range: np.ndarray,
    prob: float = 0.9,
) -> dict[str, dict[str, np.ndarray]]:
    """Expected usage vs daily mean temperature for an average-shaped day, per period."""
    temps = temp_range[:, None] + diurnal_profile(inputs)[None, :]
    lo, hi = (1 - prob) / 2, 1 - (1 - prob) / 2
    out = {}
    for i, name in enumerate(inputs.periods):
        mu = expected_usage(draws, temps, i)
        out[name] = {
            "mean": mu.mean(axis=0),
            "hdi_low": np.quantile(mu, lo, axis=0),
            "hdi_high": np.quantile(mu, hi, axis=0),
        }
    return out
