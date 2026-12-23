"""LOO comparison: needs log-likelihood and identical observed data."""

import arviz as az
import numpy as np

from src.models.diagnostics import (
    group_comparable_runs,
    model_comparison,
    observed_signature,
)


def _idata(obs, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(obs)
    mu = rng.normal(obs.mean() + shift, 0.1, size=(2, 200))
    ll = -0.5 * (obs[None, None, :] - mu[..., None]) ** 2
    return az.from_dict(
        posterior={"mu": mu},
        log_likelihood={"usage": ll},
        observed_data={"usage": obs},
        dims={"usage": ["obs"]},
        coords={"obs": np.arange(n)},
    )


def test_same_data_compares():
    obs = np.random.default_rng(1).normal(20, 3, 60)
    table = model_comparison({"a": _idata(obs), "b": _idata(obs, shift=2.0, seed=1)})
    assert table is not None
    assert set(table.index) == {"a", "b"}
    assert table.index[0] == "a"  # unshifted model fits better


def test_different_data_refuses():
    rng = np.random.default_rng(2)
    a = _idata(rng.normal(20, 3, 60))
    b = _idata(rng.normal(20, 3, 40))
    assert model_comparison({"a": a, "b": b}) is None
    assert group_comparable_runs({"a": a, "b": b}) == []


def test_missing_log_likelihood_refuses():
    obs = np.random.default_rng(3).normal(20, 3, 30)
    no_ll = az.from_dict(posterior={"mu": np.zeros((2, 50))}, observed_data={"usage": obs})
    assert model_comparison({"a": _idata(obs), "b": no_ll}) is None


def test_grouping_and_signature():
    rng = np.random.default_rng(4)
    obs1, obs2 = rng.normal(20, 3, 50), rng.normal(25, 3, 50)
    runs = {"x": _idata(obs1), "y": _idata(obs1, 1.0), "z": _idata(obs2)}
    assert group_comparable_runs(runs) == [["x", "y"]]
    assert observed_signature(runs["x"]) == observed_signature(runs["y"])
    assert observed_signature(runs["x"]) != observed_signature(runs["z"])
