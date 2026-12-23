"""Modeling tab: fit the energy model, show savings with uncertainty and model checks."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

_DISABLED_ENV = os.getenv("STREAMLIT_DISABLE_MODELING", "").lower() in ("1", "true", "yes")
_IMPORT_ERROR: Exception | None = None

if _DISABLED_ENV:
    MODELING_AVAILABLE = False
else:
    try:
        from src.analysis.savings import (
            format_savings_table,
            normal_year,
            per_install_savings,
        )
        from src.data.temperature_api import fetch_normal_year_temperature
        from src.models import energy_model as em
        from src.viz.model_plots import (
            plot_ppc_timeseries,
            plot_signature,
            plot_trace,
        )
        MODELING_AVAILABLE = True
    except Exception as e:  # pragma: no cover - exercised only when PyMC/ArviZ missing
        _IMPORT_ERROR = e
        MODELING_AVAILABLE = False

FIT_KEY = "energy_fit"


@st.cache_resource(max_entries=3, show_spinner=False)
def _fit_cached(daily: pd.DataFrame, hourly: pd.DataFrame | None, draws: int, chains: int):
    """Fit once per (data, settings); reruns and tab switches reuse the posterior."""
    inputs = em.prepare_inputs(daily, hourly)
    idata = em.fit(inputs, draws=draws, tune=draws, chains=chains, progressbar=False)
    return inputs, idata


@st.cache_data(show_spinner=False, ttl=7 * 24 * 3600)
def _normal_year_temps(lat: float, lon: float) -> pd.DataFrame:
    return fetch_normal_year_temperature(lat, lon)


def render_modeling(app_state: dict):
    """Render the Bayesian modeling tab."""
    if not MODELING_AVAILABLE:
        _render_disabled_banner()
        return

    merged_df = app_state.get("merged_df")
    if merged_df is None or "temp_f" not in merged_df.columns:
        st.info("Load usage and temperature data to fit the energy model.")
        return

    daily = merged_df[["date", "usage_kwh", "temp_f", "period"]].dropna()
    if daily.empty:
        st.error("No days with both usage and temperature.")
        return
    hourly = app_state.get("hourly_temp_df")

    st.subheader("Energy model")
    st.caption(
        "One model for all periods: usage = baseload + k_heat × heating degree-days + "
        "k_cool × cooling degree-days, with a balance point estimated from the data and "
        "Student-t noise. Each install gets its own baseload and slopes."
        + (" Degree-days use hourly temperatures." if hourly is not None else
           " Degree-days use daily mean temperatures (fetch from Open-Meteo for hourly).")
    )

    c1, c2, c3 = st.columns(3)
    draws = int(c1.number_input("Draws per chain", value=1000, min_value=200, step=100))
    chains = int(c2.number_input("Chains", value=4, min_value=2, max_value=8))
    weather = c3.selectbox("Weather year for savings", ["10-year normal", "Weather in the data"])

    if st.button("Fit model", type="primary"):
        with st.spinner("Sampling..."):
            try:
                inputs, idata = _fit_cached(daily, hourly, draws, chains)
            except MemoryError as e:
                st.error("Out of memory during sampling. Run the app locally to fit models.")
                st.caption(f"Details: {e}")
                return
            except Exception as e:
                st.error(f"Model error: {e}")
                return
        st.session_state[FIT_KEY] = {
            "inputs": inputs,
            "idata": idata,
            "draws": em.thin_posterior(idata, n=600),
            "year": _weather_year(weather, app_state, inputs),
        }
        st.rerun()  # so the Dashboard tab picks up the new fit immediately

    fit = st.session_state.get(FIT_KEY)
    if not fit:
        return
    _render_results(fit, app_state)


def _weather_year(weather: str, app_state: dict, inputs):
    config = app_state["config"]
    note = ""
    if weather == "10-year normal":
        try:
            temps = _normal_year_temps(round(config.latitude, 2), round(config.longitude, 2))
            if not temps.empty:
                return normal_year(temps, label=f"10-year normal, {normal_label(temps)}")
        except Exception:
            pass
        note = "; the 10-year normal couldn't be fetched"
    hours = inputs.temps.shape[1]
    times = (np.asarray(inputs.dates)[:, None]
             + (np.arange(hours) * np.timedelta64(1, "h"))[None, :]).ravel()
    own = pd.DataFrame({"time": times, "temp_f": inputs.temps.ravel()})
    return normal_year(own, label=f"weather in the data{note}")


def normal_label(temps: pd.DataFrame) -> str:
    years = pd.to_datetime(temps["time"]).dt.year
    return f"{years.min()}–{years.max()}"


def _render_results(fit: dict, app_state: dict):
    inputs, idata, draws, year = fit["inputs"], fit["idata"], fit["draws"], fit["year"]
    events = app_state.get("events", [])
    rate = app_state["config"].electricity_rate or 0.154

    # --- Convergence, in one line unless something is off
    n_div = int(idata.sample_stats["diverging"].sum())
    summary = em.summary_table(idata)
    max_rhat, min_ess = float(summary["r_hat"].max()), float(summary["ess_bulk"].min())
    if n_div == 0 and max_rhat <= 1.01 and min_ess >= 400:
        st.success(f"Converged: max r̂ {max_rhat:.3f}, min bulk ESS {min_ess:.0f}, no divergences.")
    else:
        st.warning(
            f"Check convergence: {n_div} divergences, max r̂ {max_rhat:.3f}, "
            f"min bulk ESS {min_ess:.0f}. Try more draws."
        )

    # --- Savings per install
    table = per_install_savings(draws, inputs.periods, events, year, rate)
    if not table.empty:
        st.subheader("Savings per install")
        st.dataframe(format_savings_table(table), use_container_width=True)
        st.caption(
            f"Annual savings in a typical year ({year.label}) at ${rate:.3f}/kWh, "
            "median with 90% credible interval. Each install is credited only with the "
            "change from the period before it. The cumulative savings chart is on the "
            "Dashboard tab."
        )

    # --- What changed, in words
    st.markdown(_interpretation(summary, inputs.periods))

    # --- Fit
    t_lo = float(np.floor(inputs.temps.mean(axis=1).min())) - 2
    t_hi = float(np.ceil(inputs.temps.mean(axis=1).max())) + 2
    temp_range = np.linspace(t_lo, t_hi, 120)
    curves = em.signature_curves(draws, inputs, temp_range)
    st.plotly_chart(
        plot_signature(inputs, curves, temp_range, float(draws["tau"].mean())),
        use_container_width=True,
    )
    predictive = em.predictive_usage(draws, inputs)
    st.plotly_chart(plot_ppc_timeseries(inputs, predictive, events), use_container_width=True)

    with st.expander("Parameters and diagnostics"):
        st.dataframe(summary, use_container_width=True)
        loo, flagged = em.pareto_k_outliers(idata, inputs)
        st.markdown(
            f"PSIS-LOO elpd {loo.elpd_loo:.0f} (SE {loo.se:.0f}), "
            f"p_loo {loo.p_loo:.1f}. Days with Pareto k > 0.7: {len(flagged)}."
        )
        if len(flagged):
            st.caption("These days pull hardest on the fit (vacations, guests, meter gaps?).")
            st.dataframe(flagged, use_container_width=True, hide_index=True)
        st.plotly_chart(plot_trace(idata, ["tau", "base", "k_heat", "k_cool"]),
                        use_container_width=True)


def _interpretation(summary: pd.DataFrame, periods: list[str]) -> str:
    def m(name):
        return summary.loc[name, "mean"]

    lines = [
        f"- **Balance point:** {m('tau'):.1f}°F "
        f"(90%: {summary.loc['tau', 'hdi_5%']:.1f} to {summary.loc['tau', 'hdi_95%']:.1f}). "
        "Below it the house needs heat."
    ]
    for prev, cur in zip(periods[:-1], periods[1:]):
        kh0, kh1 = m(f"k_heat[{prev}]"), m(f"k_heat[{cur}]")
        b0, b1 = m(f"base[{prev}]"), m(f"base[{cur}]")
        lines.append(
            f"- **{cur}:** heating {kh0:.2f} → {kh1:.2f} kWh per degree-day "
            f"({(kh1 - kh0) / kh0:+.0%}); baseload {b0:.1f} → {b1:.1f} kWh/day."
        )
    return "\n".join(lines)


def _render_disabled_banner():
    """Explain why modeling isn't available in this environment."""
    st.subheader("Bayesian Modeling")
    if _DISABLED_ENV:
        st.info(
            "Bayesian modeling is disabled in this deployment. MCMC sampling needs "
            "more memory than the Streamlit Community Cloud free tier provides. "
            "To fit models, run the app locally: `uv run streamlit run app/main.py`."
        )
    else:
        st.warning(
            "Bayesian modeling is unavailable in this environment: PyMC or ArviZ "
            "failed to import. The Dashboard tab still works. To fit models locally: "
            "`uv sync` then `uv run streamlit run app/main.py`."
        )
        if _IMPORT_ERROR is not None:
            with st.expander("Import error details"):
                st.code(f"{type(_IMPORT_ERROR).__name__}: {_IMPORT_ERROR}")
