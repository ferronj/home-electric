"""Dashboard tab: KPIs, time series, distributions, cost analysis."""

import numpy as np
import pandas as pd
import streamlit as st

from app.components.kpi_cards import render_kpi_row
from src.analysis.cost import (
    annual_usage_by_period_from_full_model,
    compute_cumulative_savings,
    compute_per_event_roi,
    compute_savings_from_full_model_result,
    estimate_annual_savings,
)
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

    # Per-event savings and ROI
    if len(periods) >= 2 and change:
        rate = config.electricity_rate
        savings = estimate_annual_savings(stats[periods[0]], stats[periods[-1]], rate)

        # If a Full Temperature model has been run this session, compute the
        # temperature-normalized savings — this is the corrected headline number
        # the project's CLAUDE.md flags the naive comparison as misleading for.
        norm = None
        if "temp_f" in display_df.columns:
            model_result = st.session_state.get("model_result")
            norm = compute_savings_from_full_model_result(
                model_result, display_df, rate_per_kwh=rate
            )

        col_sav, col_roi = st.columns(2)

        with col_sav:
            st.markdown("**Projected Annual Savings (simple comparison)**")
            st.markdown(f"- Energy: **{savings['annual_kwh_saved']:.0f} kWh/year**")
            st.markdown(f"- Cost: **${savings['annual_cost_saved']:.0f}/year**")
            st.markdown(f"- Monthly: **${savings['monthly_cost_saved']:.0f}/month**")
            after_days = stats[periods[-1]]["count"]
            if after_days < 90:
                st.caption(
                    f"Note: Only {after_days} days of post-install data. "
                    "Seasonal differences may skew this estimate. "
                    "Use the Bayesian Modeling tab for temperature-normalized analysis."
                )

            if norm:
                st.markdown("**Temperature-Normalized Annual Savings (Bayesian)**")
                st.markdown(f"- Energy: **{norm['annual_kwh_saved']:.0f} kWh/year**")
                st.markdown(f"- Cost: **${norm['annual_cost_saved']:.0f}/year**")
                st.markdown(f"- Monthly: **${norm['annual_cost_saved'] / 12:.0f}/month**")
                st.caption(
                    f"From Full Temperature model posterior means "
                    f"({norm['before_period']} → {norm['after_period']}), "
                    f"applied to {norm['n_temp_days_used']} days of historical temps."
                )

        with col_roi:
            # Credit each install with its own step change only (see compute_per_event_roi).
            annual_by_period = None
            if norm:
                annual_by_period = annual_usage_by_period_from_full_model(
                    st.session_state.get("model_result"), display_df
                )
            source = "Bayesian" if annual_by_period else "simple"
            if not annual_by_period:
                annual_by_period = {p: stats[p]["mean_daily_kwh"] * 365 for p in periods}
            roi_rows = compute_per_event_roi(periods, events, annual_by_period, rate)

            if any(r["net_cost"] for r in roi_rows):
                st.markdown(f"**ROI by install** _({source} savings)_")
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
                        "10-yr net ($)": (
                            round(r["net_10yr"], 0) if r["net_10yr"] is not None else None
                        ),
                    }
                    for r in roi_rows
                ]).set_index("Install")
                st.dataframe(table, use_container_width=True)
                st.caption(
                    "Each install is credited only with the change from the period "
                    "before it. Blank payback means savings are zero or negative."
                )
            else:
                st.caption("Add equipment cost to events for ROI analysis.")

        # Cumulative savings since the first install, against all install costs
        if events:
            first_event = sorted(events, key=lambda e: e.date)[0]
            baseline_cost = stats[periods[0]]["mean_daily_cost"]
            savings_df = compute_cumulative_savings(
                display_df, pd.Timestamp(first_event.date), baseline_cost
            )
            total_net_cost = sum(e.net_cost for e in events if e.equipment_cost) or None
            if not savings_df.empty:
                fig_cum = plot_cumulative_savings(
                    savings_df,
                    "all installs",
                    equipment_cost=total_net_cost,
                )
                st.plotly_chart(fig_cum, use_container_width=True)

    # --- RAW DATA ---
    with st.expander("Raw Daily Data"):
        st.dataframe(display_df, use_container_width=True)
        csv = display_df.to_csv(index=False)
        st.download_button("Download CSV", csv, "daily_usage.csv", "text/csv")
