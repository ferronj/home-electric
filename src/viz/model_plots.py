"""Plotly figures for the energy model."""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.models.signature import ModelInputs

PALETTE = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]


def _band(fig, x, low, high, color, name, **kw):
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([high, low[::-1]]),
            fill="toself",
            fillcolor=color,
            opacity=0.2,
            line=dict(width=0),
            hoverinfo="skip",
            name=name,
            showlegend=False,
        ),
        **kw,
    )


def _event_lines(fig, events):
    for event in events:
        x = str(event.date)
        fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper",
                      line=dict(color="gray", dash="dash", width=1))
        fig.add_annotation(x=x, y=1, yref="paper", text=event.label,
                           showarrow=False, yshift=10, font=dict(size=11))


def plot_signature(
    inputs: ModelInputs,
    curves: dict[str, dict[str, np.ndarray]],
    temp_range: np.ndarray,
    tau_mean: float,
) -> go.Figure:
    """Daily usage vs daily mean temperature, with each period's fitted curve and 90% band."""
    fig = go.Figure()
    temp_mean = inputs.temps.mean(axis=1)
    for i, name in enumerate(inputs.periods):
        color = PALETTE[i % len(PALETTE)]
        m = inputs.period_idx == i
        fig.add_trace(go.Scatter(
            x=temp_mean[m], y=inputs.usage[m], mode="markers", name=name,
            marker=dict(color=color, size=5, opacity=0.35),
        ))
        c = curves[name]
        _band(fig, temp_range, c["hdi_low"], c["hdi_high"], color, name)
        fig.add_trace(go.Scatter(
            x=temp_range, y=c["mean"], mode="lines", name=f"{name} fit",
            line=dict(color=color, width=3),
        ))
    fig.add_vline(x=tau_mean, line_dash="dot", line_color="gray",
                  annotation_text=f"balance point {tau_mean:.1f}°F")
    fig.update_layout(
        title="Energy signature",
        xaxis_title="Daily mean temperature (°F)",
        yaxis_title="Usage (kWh/day)",
        height=450,
    )
    return fig


def plot_ppc_timeseries(inputs: ModelInputs, predictive: np.ndarray, events) -> go.Figure:
    """Metered usage against the model's posterior predictive 90% band, over time."""
    x = np.asarray(inputs.dates)
    lo, hi = np.quantile(predictive, [0.05, 0.95], axis=0)
    coverage = float(((inputs.usage >= lo) & (inputs.usage <= hi)).mean())
    weekly = pd.Series(inputs.usage).rolling(7, center=True).mean()

    fig = go.Figure()
    _band(fig, x, lo, hi, PALETTE[0], "90% predictive")
    fig.add_trace(go.Scatter(x=x, y=np.median(predictive, axis=0), mode="lines",
                             name="model median", line=dict(color=PALETTE[0], width=1)))
    fig.add_trace(go.Scatter(x=x, y=inputs.usage, mode="markers", name="metered",
                             marker=dict(color="black", size=3, opacity=0.5)))
    fig.add_trace(go.Scatter(x=x, y=weekly, mode="lines", name="metered, 7-day avg",
                             line=dict(color="black", width=1.5)))
    _event_lines(fig, events)
    fig.update_layout(
        title=f"Posterior predictive check: {coverage:.0%} of days inside the 90% band",
        xaxis_title="Date", yaxis_title="Usage (kWh/day)", height=420,
        hovermode="x unified",
    )
    return fig


def plot_counterfactual(savings: pd.DataFrame, total_cost: float | None) -> go.Figure:
    """Cumulative dollars saved versus the baseline house under the same weather."""
    fig = go.Figure()
    x = np.asarray(savings["date"])
    _band(fig, x, savings["cum_usd_low"].to_numpy(), savings["cum_usd_high"].to_numpy(),
          PALETTE[2], "90% interval")
    fig.add_trace(go.Scatter(x=x, y=savings["cum_usd"], mode="lines", name="cumulative savings",
                             line=dict(color=PALETTE[2], width=3)))
    if total_cost:
        fig.add_hline(y=total_cost, line_dash="dash", line_color="red",
                      annotation_text=f"Net install cost ${total_cost:,.0f}")
    fig.update_layout(
        title="Cumulative savings vs. the baseline house, same weather",
        xaxis_title="Date", yaxis_title="Savings ($)", height=400,
    )
    return fig


def plot_trace(idata: az.InferenceData, var_names: list[str]) -> go.Figure:
    """Per-chain trace (right) and pooled histogram (left) for each scalar component."""
    post = idata.posterior
    series = []
    for var in var_names:
        da = post[var]
        if da.ndim == 2:
            series.append((var, da.values))
        else:
            dim = [d for d in da.dims if d not in ("chain", "draw")][0]
            for label in da[dim].values:
                series.append((f"{var}[{label}]", da.sel({dim: label}).values))

    fig = make_subplots(
        rows=len(series), cols=2, column_widths=[0.3, 0.7],
        subplot_titles=[t for name, _ in series for t in (name, "")],
        vertical_spacing=min(0.04, 0.5 / max(len(series), 1)),
    )
    for row, (_, vals) in enumerate(series, start=1):
        fig.add_trace(go.Histogram(x=vals.ravel(), nbinsx=40, marker_color=PALETTE[0],
                                   showlegend=False), row=row, col=1)
        for chain in range(vals.shape[0]):
            fig.add_trace(go.Scatter(y=vals[chain], mode="lines", showlegend=False,
                                     line=dict(width=0.5, color=PALETTE[chain % len(PALETTE)])),
                          row=row, col=2)
    fig.update_layout(height=140 * len(series), margin=dict(t=30))
    return fig
