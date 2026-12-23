"""Cost analysis, ROI, and payback calculations."""

import pandas as pd


def compute_electricity_rate(interval_df: pd.DataFrame) -> float:
    """
    Derive blended $/kWh rate from PGN interval data.
    Returns weighted average: sum(cost) / sum(usage_kwh).
    """
    total_cost = interval_df["cost"].sum()
    total_kwh = interval_df["usage_kwh"].sum()
    if total_kwh == 0:
        return 0.0
    return total_cost / total_kwh


def estimate_annual_savings(
    before_stats: dict,
    after_stats: dict,
    rate_per_kwh: float,
) -> dict:
    """
    Project annual savings from simple mean comparison.

    Returns annual_kwh_saved, annual_cost_saved, monthly_cost_saved.
    """
    daily_kwh_saved = before_stats["mean_daily_kwh"] - after_stats["mean_daily_kwh"]
    annual_kwh = daily_kwh_saved * 365
    annual_cost = annual_kwh * rate_per_kwh
    return {
        "daily_kwh_saved": daily_kwh_saved,
        "annual_kwh_saved": annual_kwh,
        "annual_cost_saved": annual_cost,
        "monthly_cost_saved": annual_cost / 12,
    }


def compute_roi_payback(
    equipment_cost: float,
    annual_savings: float,
) -> dict:
    """
    Simple payback period and cumulative savings projections.
    """
    if annual_savings <= 0:
        return {
            "simple_payback_years": float("inf"),
            "monthly_savings": 0.0,
            "total_savings_5yr": 0.0,
            "total_savings_10yr": 0.0,
        }

    return {
        "simple_payback_years": equipment_cost / annual_savings,
        "monthly_savings": annual_savings / 12,
        "total_savings_5yr": annual_savings * 5 - equipment_cost,
        "total_savings_10yr": annual_savings * 10 - equipment_cost,
    }


def compute_cumulative_savings(
    df: pd.DataFrame,
    event_date: pd.Timestamp,
    baseline_daily_cost: float,
) -> pd.DataFrame:
    """
    Compute cumulative dollar savings since an event date.

    Returns DataFrame with: date, daily_saving, cumulative_saving
    """
    after = df[df["date"] >= event_date].copy()
    after["daily_saving"] = baseline_daily_cost - after["daily_cost"]
    after["cumulative_saving"] = after["daily_saving"].cumsum()
    return after[["date", "daily_saving", "cumulative_saving"]].reset_index(drop=True)


def compute_per_event_roi(
    periods: list[str],
    events: list,
    annual_kwh_by_period: dict[str, float],
    rate_per_kwh: float,
) -> list[dict]:
    """
    Credit each install with only its own step change in annual usage.

    `periods` must be chronological ("Baseline", "After A", "After B", ...).
    Event k is credited with usage(period before it) - usage(its own period), and
    its payback uses only its own net cost. A final "All installs" row compares
    the first and last periods against the summed net cost.
    """
    rows = []
    by_label = {f"After {e.label}": e for e in events}
    total_cost = 0.0
    for prev, cur in zip(periods[:-1], periods[1:]):
        event = by_label.get(cur)
        if event is None or prev not in annual_kwh_by_period or cur not in annual_kwh_by_period:
            continue
        kwh = annual_kwh_by_period[prev] - annual_kwh_by_period[cur]
        cost_saved = kwh * rate_per_kwh
        net_cost = event.net_cost if event.equipment_cost else None
        if net_cost:
            total_cost += net_cost
        roi = compute_roi_payback(net_cost, cost_saved) if net_cost else None
        rows.append({
            "install": event.label,
            "net_cost": net_cost,
            "annual_kwh_saved": kwh,
            "annual_cost_saved": cost_saved,
            "payback_years": roi["simple_payback_years"] if roi else None,
            "net_10yr": roi["total_savings_10yr"] if roi else None,
        })

    if len(rows) >= 2 and periods[0] in annual_kwh_by_period and periods[-1] in annual_kwh_by_period:
        kwh = annual_kwh_by_period[periods[0]] - annual_kwh_by_period[periods[-1]]
        cost_saved = kwh * rate_per_kwh
        roi = compute_roi_payback(total_cost, cost_saved) if total_cost else None
        rows.append({
            "install": "All installs",
            "net_cost": total_cost or None,
            "annual_kwh_saved": kwh,
            "annual_cost_saved": cost_saved,
            "payback_years": roi["simple_payback_years"] if roi else None,
            "net_10yr": roi["total_savings_10yr"] if roi else None,
        })
    return rows
