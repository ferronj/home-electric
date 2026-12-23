"""PyMC energy model: interpolation exactness and parameter recovery on a known house."""

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest

from src.analysis.savings import normal_year, per_install_savings
from src.models import energy_model as em
from tests.synthetic import TRUTH, synthetic_house


def test_degree_day_interpolation_is_exact_between_grid_points():
    rng = np.random.default_rng(3)
    temps = rng.normal(55, 10, size=(50, 24))
    hdd_tab, cdd_tab = em.degree_day_tables(temps)
    tau = pt.dscalar("tau")
    f = pytensor.function([tau], em._interp_tables(tau, pt.as_tensor(hdd_tab), pt.as_tensor(cdd_tab)))
    for t in (47.3, 58.0, 61.13, 72.9):
        hdd, cdd = f(t)
        direct_h = np.maximum(t - temps, 0).mean(axis=1)
        direct_c = np.maximum(temps - t, 0).mean(axis=1)
        # Piecewise linear in tau with kinks at hourly temps: grid error is tiny.
        assert np.max(np.abs(hdd - direct_h)) < 0.02
        assert np.max(np.abs(cdd - direct_c)) < 0.02


@pytest.fixture(scope="module")
def recovered():
    daily, hourly = synthetic_house(seed=2)
    inputs = em.prepare_inputs(daily, hourly)
    idata = em.fit(inputs, draws=500, tune=500, chains=4, progressbar=False)
    return inputs, idata, hourly


def test_sampler_is_healthy(recovered):
    _, idata, _ = recovered
    summary = em.summary_table(idata)
    assert int(idata.sample_stats["diverging"].sum()) == 0
    assert summary["r_hat"].max() <= 1.01
    assert summary["ess_bulk"].min() >= 400


def test_recovers_known_parameters(recovered):
    inputs, idata, _ = recovered
    post = idata.posterior
    assert abs(float(post["tau"].mean()) - TRUTH["tau"]) < 1.5
    for period in inputs.periods:
        kh = float(post["k_heat"].sel(period=period).mean())
        assert kh == pytest.approx(TRUTH["k_heat"][period], rel=0.15)
    # The water heater's effect shows up as a baseload drop, not in the slopes.
    base = post["base"]
    drop = float((base.sel(period="After Water Heater") - base.sel(period="After Heat Pump")).mean())
    assert drop == pytest.approx(TRUTH["base"]["After Water Heater"] - TRUTH["base"]["After Heat Pump"], abs=1.5)


def test_recovers_known_savings(recovered):
    inputs, idata, hourly = recovered
    from datetime import date

    from src.data.schemas import EquipmentEvent

    events = [
        EquipmentEvent("heat_pump", "Heat Pump", date(2024, 11, 6), equipment_cost=17000.0),
        EquipmentEvent("water_heater", "Water Heater", date(2025, 8, 28), equipment_cost=4200.0),
    ]
    year = normal_year(hourly)
    draws = em.thin_posterior(idata, n=1000)
    table = per_install_savings(draws, inputs.periods, events, year, 0.157).set_index("install")

    hdd, cdd = year.at(np.array([TRUTH["tau"]]))
    def annual(p):
        return (TRUTH["base"][p] * 365.25 + TRUTH["k_heat"][p] * hdd[0] + TRUTH["k_cool"][p] * cdd[0])
    true_hp = annual("Baseline") - annual("After Heat Pump")
    true_wh = annual("After Heat Pump") - annual("After Water Heater")
    hp, wh = table.loc["Heat Pump"], table.loc["Water Heater"]
    assert hp["kwh_per_year"] == pytest.approx(true_hp, rel=0.10)
    assert wh["kwh_per_year"] == pytest.approx(true_wh, rel=0.20)
    assert hp["kwh_low"] < hp["kwh_per_year"] < hp["kwh_high"]


def test_pareto_k_table(recovered):
    inputs, idata, _ = recovered
    loo, flagged = em.pareto_k_outliers(idata, inputs)
    assert np.isfinite(loo.elpd_loo)
    assert list(flagged.columns) == ["date", "period", "usage_kwh", "pareto_k"]
