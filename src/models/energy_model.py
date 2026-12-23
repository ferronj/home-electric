"""One Bayesian energy-signature model for daily household electricity use.

For day d in period p (Baseline, After <install>, ...):

    HDD_d(tau) = mean over the day's hours of max(0, tau - T_h)      [degF-day]
    CDD_d(tau) = mean over the day's hours of max(0, T_h - tau)
    mu_d       = base[p] + k_heat[p] * HDD_d + k_cool[p] * CDD_d      [kWh/day]
    usage_d    ~ StudentT(nu, mu_d, sigma[p] * sqrt(mu_d / mean_usage))

- tau, the balance point, is estimated and shared across periods. It is a
  property of the house (insulation, internal gains, thermostat habits), while
  the installs change how many kWh each degree of heating or cooling costs
  (k_heat, k_cool) and the always-on load (base, e.g. a heat pump water heater).
- Degree-days come from hourly temperatures when available. Averaging the hinge
  over the day's hours makes mu a smooth function of tau, which is what makes
  the balance point identifiable and easy for NUTS. With daily means only
  (H = 1) the model still works, with a sharper kink.
- Student-t noise absorbs vacation and guest days; the scale grows with load
  because high-heating days are noisier than mild ones.

Inputs are one row per day (long format), so there is no padding, pivoting or
imputation of missing cells.
"""

from __future__ import annotations

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from src.models.signature import (  # noqa: F401  (re-exported for callers)
    CORE_VARS,
    TAU_GRID,
    ModelInputs,
    degree_day_tables,
    diurnal_profile,
    expected_usage,
    predictive_usage,
    prepare_inputs,
    signature_curves,
    thin_posterior,
)

def _interp_tables(tau, hdd_tab, cdd_tab, grid: np.ndarray = TAU_GRID):
    """Linear interpolation of the degree-day tables at a (symbolic) tau."""
    step = float(grid[1] - grid[0])
    g = pt.clip((tau - grid[0]) / step, 0.0, len(grid) - 1 - 1e-6)
    i = pt.cast(pt.floor(g), "int64")
    w = g - i
    hdd = hdd_tab[:, i] * (1 - w) + hdd_tab[:, i + 1] * w
    cdd = cdd_tab[:, i] * (1 - w) + cdd_tab[:, i + 1] * w
    return hdd, cdd


def build_model(inputs: ModelInputs, tau_prior: tuple[float, float] = (60.0, 6.0)) -> pm.Model:
    """Build the PyMC model. Priors are weakly informative and scaled to the data."""
    usage = inputs.usage
    mean_usage = float(np.mean(usage))
    base_guess = float(np.quantile(usage, 0.2))

    hdd_tab, cdd_tab = degree_day_tables(inputs.temps)

    coords = {"period": inputs.periods, "day": np.arange(inputs.n_days)}
    with pm.Model(coords=coords) as model:
        pidx = pm.Data("period_idx", inputs.period_idx, dims="day")

        tau = pm.Normal("tau", mu=tau_prior[0], sigma=tau_prior[1])
        base = pm.LogNormal("base", mu=np.log(max(base_guess, 1.0)), sigma=0.75, dims="period")
        k_heat = pm.HalfNormal("k_heat", sigma=3.0, dims="period")
        k_cool = pm.HalfNormal("k_cool", sigma=2.0, dims="period")
        sigma = pm.HalfNormal("sigma", sigma=float(np.std(usage)), dims="period")
        nu = pm.Gamma("nu", alpha=2.0, beta=0.1)

        hdd, cdd = _interp_tables(tau, pt.as_tensor(hdd_tab), pt.as_tensor(cdd_tab))
        mu = base[pidx] + k_heat[pidx] * hdd + k_cool[pidx] * cdd
        scale = sigma[pidx] * pt.sqrt(mu / mean_usage)

        pm.StudentT("usage", nu=nu, mu=mu, sigma=scale, observed=usage, dims="day")
    return model


def fit(
    inputs: ModelInputs,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    seed: int | None = 0,
    **kwargs,
) -> az.InferenceData:
    """Sample with NUTS and keep pointwise log-likelihood for PSIS-LOO."""
    model = build_model(inputs)
    kwargs.setdefault("target_accept", 0.9)
    with model:
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            random_seed=seed,
            idata_kwargs={"log_likelihood": True},
            **kwargs,
        )
    return idata


def summary_table(idata: az.InferenceData, prob: float = 0.9) -> pd.DataFrame:
    """Posterior summary of the core parameters."""
    return az.summary(idata, var_names=CORE_VARS, hdi_prob=prob)


def pareto_k_outliers(idata: az.InferenceData, inputs: ModelInputs, threshold: float = 0.7):
    """Days the fit leans on hardest (PSIS-LOO Pareto k above threshold)."""
    loo = az.loo(idata, pointwise=True)
    k = np.asarray(loo.pareto_k)
    flagged = np.where(k > threshold)[0]
    table = pd.DataFrame({
        "date": inputs.dates[flagged].date,
        "period": [inputs.periods[i] for i in inputs.period_idx[flagged]],
        "usage_kwh": inputs.usage[flagged].round(1),
        "pareto_k": k[flagged].round(2),
    }).sort_values("pareto_k", ascending=False)
    return loo, table
