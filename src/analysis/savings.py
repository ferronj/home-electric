"""Weather-normalized savings, per-install ROI and counterfactuals from the energy model.

Everything here works on posterior draws, so every number comes with a range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.signature import TAU_GRID, ModelInputs, expected_usage

DAYS_PER_YEAR = 365.25


@dataclass
class NormalYear:
    """Annual heating/cooling degree-days of a typical year, tabulated over tau."""

    grid: np.ndarray
    hdd: np.ndarray  # degF-days per year at each grid balance point
    cdd: np.ndarray
    label: str

    def at(self, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.interp(tau, self.grid, self.hdd), np.interp(tau, self.grid, self.cdd)


def normal_year(
    hourly_temps: pd.DataFrame,
    grid: np.ndarray = TAU_GRID,
    label: str | None = None,
) -> NormalYear:
    """
    Typical-year degree-days from hourly (or daily) temperatures.

    Computes daily HDD/CDD at every grid balance point, averages them by day of
    year across all years present, and sums over the year. With ten years of
    history this is a weather normal; with the data's own year or two it is the
    best available stand-in. Expects columns time and temp_f.
    """
    df = hourly_temps.dropna(subset=["temp_f"]).copy()
    t = pd.to_datetime(df["time"])
    df["date"] = t.dt.normalize()
    df["hour"] = t.dt.hour
    wide = df.drop_duplicates(["date", "hour"]).pivot(index="date", columns="hour", values="temp_f")
    temps = wide.to_numpy(dtype=float)  # (days, H); NaN where an hour is missing

    # Chunk by ~a year to keep the (days, H, G) intermediate small.
    hdd_parts, cdd_parts = [], []
    for start_row in range(0, len(temps), 366):
        chunk = temps[start_row:start_row + 366]
        diff = grid[None, None, :] - chunk[:, :, None]
        hdd_parts.append(np.nanmean(np.maximum(diff, 0.0), axis=1))
        cdd_parts.append(np.nanmean(np.maximum(-diff, 0.0), axis=1))
    daily = pd.DataFrame(
        np.hstack([np.vstack(hdd_parts), np.vstack(cdd_parts)]), index=wide.index
    )
    doy = np.minimum(daily.index.dayofyear, 365)  # fold Feb 29 / Dec 31 of leap years
    by_doy = daily.groupby(doy).mean()
    if len(by_doy) < 365:
        # Partial coverage: scale the observed days up to a full year.
        by_doy = by_doy * (365 / len(by_doy))
    annual = by_doy.sum().to_numpy() * (DAYS_PER_YEAR / 365)
    g = len(grid)
    years = sorted(set(daily.index.year))
    label = label or (f"{years[0]}–{years[-1]}" if len(years) > 1 else str(years[0]))
    return NormalYear(grid=grid, hdd=annual[:g], cdd=annual[g:], label=label)


def annual_usage_draws(draws: dict[str, np.ndarray], year: NormalYear) -> np.ndarray:
    """Annual kWh each period's house would use in the normal year: (n_draws, n_periods)."""
    hdd, cdd = year.at(draws["tau"])
    return (
        draws["base"] * DAYS_PER_YEAR
        + draws["k_heat"] * hdd[:, None]
        + draws["k_cool"] * cdd[:, None]
    )


def _interval(x: np.ndarray, prob: float) -> tuple[float, float, float]:
    lo, hi = (1 - prob) / 2, 1 - (1 - prob) / 2
    return float(np.median(x)), float(np.quantile(x, lo)), float(np.quantile(x, hi))


def per_install_savings(
    draws: dict[str, np.ndarray],
    periods: list[str],
    events: list,
    year: NormalYear,
    rate_per_kwh: float,
    prob: float = 0.9,
    horizon_years: float = 15.0,
) -> pd.DataFrame:
    """
    Normal-year savings and payback per install, with credible intervals.

    Install k is credited with annual(period before it) - annual(its period), so
    the heat pump and the water heater each get only their own step. An
    "All installs" row compares the first and last periods against total cost.
    """
    annual = annual_usage_draws(draws, year)
    by_label = {f"After {e.label}": e for e in events}
    steps = []
    for k in range(1, len(periods)):
        event = by_label.get(periods[k])
        if event is not None:
            steps.append((event.label, k - 1, k, event.net_cost if event.equipment_cost else None))
    if len(steps) >= 2:
        costs = [c for *_, c in steps if c]
        steps.append(("All installs", 0, len(periods) - 1, sum(costs) if costs else None))

    rows = []
    for label, a, b, cost in steps:
        kwh = annual[:, a] - annual[:, b]
        usd = kwh * rate_per_kwh
        kwh_m, kwh_lo, kwh_hi = _interval(kwh, prob)
        usd_m, usd_lo, usd_hi = _interval(usd, prob)
        row = {
            "install": label,
            "net_cost": cost,
            "kwh_per_year": kwh_m,
            "kwh_low": kwh_lo,
            "kwh_high": kwh_hi,
            "usd_per_year": usd_m,
            "usd_low": usd_lo,
            "usd_high": usd_hi,
            "p_saves": float((kwh > 0).mean()),
            "payback_years": None,
            "payback_low": None,
            "payback_high": None,
            "p_payback_within_horizon": None,
        }
        if cost:
            # Draws with no saving never pay back. Use a large sentinel so quantile
            # interpolation stays finite, then map it back to inf.
            never = 1e12
            payback = np.where(usd > 0, cost / np.where(usd > 0, usd, 1.0), never)
            pb_m, pb_lo, pb_hi = (
                np.inf if v >= never / 10 else v for v in _interval(payback, prob)
            )
            row.update({
                "payback_years": pb_m,
                "payback_low": pb_lo,
                "payback_high": pb_hi,
                "p_payback_within_horizon": float((payback <= horizon_years).mean()),
            })
        rows.append(row)
    return pd.DataFrame(rows)


def counterfactual_savings(
    draws: dict[str, np.ndarray],
    inputs: ModelInputs,
    rate_per_kwh: float,
    prob: float = 0.9,
) -> pd.DataFrame:
    """
    Cumulative savings since the first install, against the baseline house.

    For each day after the first install, the baseline period's parameters
    predict what the old house would have used under that day's actual weather;
    savings are that minus metered usage. Returns date, mean and interval of
    cumulative dollars.
    """
    after = inputs.period_idx > 0
    if not after.any():
        return pd.DataFrame(columns=["date", "cum_usd", "cum_usd_low", "cum_usd_high"])
    baseline_mu = expected_usage(draws, inputs.temps[after], 0)  # (draws, days)
    daily_usd = (baseline_mu - inputs.usage[after][None, :]) * rate_per_kwh
    cum = np.cumsum(daily_usd, axis=1)
    lo, hi = (1 - prob) / 2, 1 - (1 - prob) / 2
    return pd.DataFrame({
        "date": inputs.dates[after],
        "cum_usd": cum.mean(axis=0),
        "cum_usd_low": np.quantile(cum, lo, axis=0),
        "cum_usd_high": np.quantile(cum, hi, axis=0),
    })


def format_savings_table(table: pd.DataFrame) -> pd.DataFrame:
    """Human-readable version of per_install_savings output."""
    def rng(m, lo, hi, fmt):
        return f"{fmt.format(m)} ({fmt.format(lo)} to {fmt.format(hi)})"

    rows = []
    for r in table.itertuples():
        payback = "n/a"
        if r.payback_years is not None:
            payback = "never" if not np.isfinite(r.payback_years) else (
                rng(r.payback_years, r.payback_low, r.payback_high, "{:.1f}")
                if np.isfinite(r.payback_high) else f"{r.payback_years:.1f} ({r.payback_low:.1f}+)"
            )
        rows.append({
            "Install": r.install,
            "Net cost": f"${r.net_cost:,.0f}" if r.net_cost else "—",
            "kWh/yr saved": rng(r.kwh_per_year, r.kwh_low, r.kwh_high, "{:,.0f}"),
            "$/yr saved": rng(r.usd_per_year, r.usd_low, r.usd_high, "${:,.0f}"),
            "Payback (yr)": payback,
            "P(payback ≤ 15 yr)": (
                f"{r.p_payback_within_horizon:.0%}"
                if r.p_payback_within_horizon is not None else "—"
            ),
        })
    return pd.DataFrame(rows).set_index("Install")
