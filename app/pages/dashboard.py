"""Dashboard tab: KPIs, time series, distributions, cost analysis."""

import pandas as pd
import streamlit as st

from app.components.kpi_cards import render_kpi_row
from src.analysis.cost import (
    compute_cumulative_savings,
    compute_per_event_roi,
    estimate_annual_savings,
)
from src.analysis.savings import (
    counterfactual_savings,
    format_savings_table,
    per_install_savings,
)
from src.viz.model_plots import plot_counterfactual
from src.data.cleaning import period_order
from src.analysis.daily_usage import (
    compute_heating_cooling_degree_days,
    compute_period_statistics,
    compute_usage_change,
)
from src.viz.plots import (
    plot_cumulative_savings,
    plot_daily_usage_timeseries,
    plot_monthly_cost_comparison,
    plot_temperature_vs_usage,
    plot_usage_distribution,
)


def render_dashboard(app_state: dict):
    """Render the dashboard tab."""
    daily_df = app_state.get("daily_df")
    merged_df = app_state.get("merged_df")
    events = app_state.get("events", [])
    config = app_state.get("config")

    if daily_df is None:
        st.info("Upload electricity usage data or place CSV files in data/raw/ to get started.")
        return

    # Use merged if available (has temperature), otherwise daily
    display_df = merged_df if merged_df is not None else daily_df

    # --- KPI ROW ---
    stats = compute_period_statistics(display_df)
    change = None
    periods = period_order(display_df) or list(stats.keys())
    if len(periods) >= 2:
        change = compute_usage_change(stats, periods[0], periods[-1])

    render_kpi_row(stats, change, rate=config.electricity_rate, periods=periods)

    st.divider()

    # --- TIME SERIES ---
    col_temp, col_avg = st.columns(2)
    show_temp = col_temp.checkbox("Show temperature", value=False)
    show_avg = col_avg.checkbox("Show 7-day average", value=True)

    fig_ts = plot_daily_usage_timeseries(
        display_df, events,
        show_temperature=show_temp and "temp_f" in display_df.columns,
        show_rolling_avg=show_avg,
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # --- DISTRIBUTION + SCATTER ---
    col_dist, col_scatter = st.columns(2)

    with col_dist:
        if "period" in display_df.columns:
            fig_dist = plot_usage_distribution(display_df)
            st.plotly_chart(fig_dist, use_container_width=True)

    with col_scatter:
        if merged_df is not None and "temp_f" in merged_df.columns:
            fig_scatter = plot_temperature_vs_usage(merged_df)
            st.plotly_chart(fig_scatter, use_container_width=True)

    # --- COST ANALYSIS ---
    st.divider()
    st.subheader("Cost Analysis")

    if "period" in display_df.columns:
        fig_cost = plot_monthly_cost_comparison(display_df)
        st.plotly_chart(fig_cost, use_container_width=True)

    # Degree-day efficiency comparison (kWh per HDD/CDD)
    if (
        "temp_f" in display_df.columns
        and "period" in display_df.columns
        and len(periods) >= 2
    ):
        dd_df = compute_heating_cooling_degree_days(display_df, base_temp_f=65.0)
        rows = []
        for p in periods:
            sub = dd_df[dd_df["period"] == p]
            total_hdd = sub["hdd"].sum()
            total_cdd = sub["cdd"].sum()
            total_kwh = sub["usage_kwh"].sum()
            kwh_per_hdd = total_kwh / total_hdd if total_hdd > 0 else float("nan")
            kwh_per_cdd = total_kwh / total_cdd if total_cdd > 0 else float("nan")
            rows.append({
                "Period": p,
                "Days": len(sub),
                "Total HDD": round(total_hdd, 0),
                "Total CDD": round(total_cdd, 0),
                "kWh / HDD": round(kwh_per_hdd, 2),
                "kWh / CDD": round(kwh_per_cdd, 2),
            })
        dd_summary = pd.DataFrame(rows).set_index("Period")
        st.markdown("**Degree-Day Efficiency** _(base 65°F)_")
        st.dataframe(dd_summary, use_container_width=True)
        st.caption(
            "Lower kWh/HDD after install = more efficient heating. "
            "kWh/CDD covers cooling-side efficiency (less meaningful when cooling load is small)."
        )

    # Per-install savings and ROI
    if len(periods) >= 2 and change:
        rate = config.electricity_rate
        fit = st.session_state.get("energy_fit")
        if fit:
            _render_model_savings(fit, events, rate)
        else:
            _render_simple_savings(stats, periods, events, rate, display_df)

    # --- RAW DATA ---
    with st.expander("Raw Daily Data"):
        st.dataframe(display_df, use_container_width=True)
        csv = display_df.to_csv(index=False)
        st.download_button("Download CSV", csv, "daily_usage.csv", "text/csv")


def _render_model_savings(fit: dict, events: list, rate: float):
    """Weather-normalized savings and payback from the energy model, with ranges."""
    inputs, draws, year = fit["inputs"], fit["draws"], fit["year"]
    table = per_install_savings(draws, inputs.periods, events, year, rate)
    st.markdown("**Savings per install** _(energy model, weather-normalized)_")
    if not table.empty:
        st.dataframe(format_savings_table(table), use_container_width=True)
    st.caption(
        f"Typical year: {year.label}. Median with 90% credible interval at "
        f"${rate:.3f}/kWh. Each install is credited only with the change from the period "
        "before it."
    )
    cf = counterfactual_savings(draws, inputs, rate)
    if not cf.empty:
        total_cost = sum(e.net_cost for e in events if e.equipment_cost) or None
        st.plotly_chart(plot_counterfactual(cf, total_cost), use_container_width=True)


def _render_simple_savings(stats, periods, events, rate, display_df):
    """Period-mean comparison. Confounded by weather; the energy model corrects for it."""
    savings = estimate_annual_savings(stats[periods[0]], stats[periods[-1]], rate)
    col_sav, col_roi = st.columns(2)
    with col_sav:
        st.markdown("**Projected annual savings** _(simple comparison of period means)_")
        st.markdown(f"- Energy: **{savings['annual_kwh_saved']:.0f} kWh/year**")
        st.markdown(f"- Cost: **${savings['annual_cost_saved']:.0f}/year**")
        st.caption(
            "Not adjusted for weather: a mild winter after an install looks like savings. "
            "Fit the energy model on the Bayesian Modeling tab for weather-normalized "
            "savings with uncertainty."
        )
    with col_roi:
        annual = {p: stats[p]["mean_daily_kwh"] * 365 for p in periods}
        roi_rows = compute_per_event_roi(periods, events, annual, rate)
        if any(r["net_cost"] for r in roi_rows):
            st.markdown("**ROI by install** _(simple comparison)_")
            table = pd.DataFrame([
                {
                    "Install": r["install"],
                    "Net cost ($)": r["net_cost"],
                    "Annual savings ($)": round(r["annual_cost_saved"], 0),
                    "Payback (yr)": (
                        round(r["payback_years"], 1)
                        if r["payback_years"] is not None and r["payback_years"] < 100
                        else None
                    ),
                }
                for r in roi_rows
            ]).set_index("Install")
            st.dataframe(table, use_container_width=True)
        else:
            st.caption("Add equipment cost to events for ROI analysis.")

    if events:
        first_event = sorted(events, key=lambda e: e.date)[0]
        savings_df = compute_cumulative_savings(
            display_df, pd.Timestamp(first_event.date), stats[periods[0]]["mean_daily_cost"]
        )
        total_net_cost = sum(e.net_cost for e in events if e.equipment_cost) or None
        if not savings_df.empty:
            st.plotly_chart(
                plot_cumulative_savings(savings_df, "all installs", equipment_cost=total_net_cost),
                use_container_width=True,
            )
