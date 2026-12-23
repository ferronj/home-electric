"""Model diagnostics: convergence checks and model comparison."""

import hashlib

import arviz as az
import numpy as np
import pandas as pd


def check_rhat(idata: az.InferenceData, threshold: float = 1.01) -> dict:
    """Check rhat for all parameters. Returns {param: {rhat, ok}}."""
    summary = az.summary(idata)
    result = {}
    for param in summary.index:
        rhat = summary.loc[param, "r_hat"]
        result[param] = {"rhat": float(rhat), "ok": rhat <= threshold}
    return result


def check_ess(
    idata: az.InferenceData, min_ess_per_chain: int = 100
) -> dict:
    """Check effective sample size. Returns {param: {ess_bulk, ok}}."""
    summary = az.summary(idata)
    result = {}
    for param in summary.index:
        ess = summary.loc[param, "ess_bulk"]
        result[param] = {"ess_bulk": float(ess), "ok": ess >= min_ess_per_chain}
    return result


def count_divergences(idata: az.InferenceData) -> int:
    """Count divergent transitions across all chains."""
    if "sample_stats" not in idata.groups():
        return 0
    diverging = idata.sample_stats.get("diverging")
    if diverging is None:
        return 0
    return int(diverging.sum().values)


def generate_diagnostics_report(idata: az.InferenceData, model_name: str) -> dict:
    """
    Generate a structured diagnostics report.

    Returns:
        convergence_ok: bool
        warnings: list of warning strings
        recommendations: list of recommendation strings
    """
    rhat_results = check_rhat(idata)
    ess_results = check_ess(idata)
    n_divergences = count_divergences(idata)

    warnings = []
    recommendations = []

    # Check rhat
    bad_rhat = [k for k, v in rhat_results.items() if not v["ok"]]
    if bad_rhat:
        warnings.append(f"r_hat > 1.01 for: {', '.join(bad_rhat)}")
        recommendations.append("Consider increasing tune/draws or reparameterizing")

    # Check ESS
    bad_ess = [k for k, v in ess_results.items() if not v["ok"]]
    if bad_ess:
        warnings.append(f"Low ESS for: {', '.join(bad_ess)}")
        recommendations.append("Consider increasing draws or adding more data")

    # Check divergences
    if n_divergences > 0:
        warnings.append(f"{n_divergences} divergent transitions detected")
        recommendations.append("Consider increasing target_accept or reparameterizing")

    return {
        "model_name": model_name,
        "convergence_ok": len(warnings) == 0,
        "n_divergences": n_divergences,
        "warnings": warnings,
        "recommendations": recommendations,
    }


def observed_signature(idata: az.InferenceData) -> str | None:
    """Hash of the observed data, so LOO only compares models fit to the same data."""
    if "observed_data" not in idata.groups():
        return None
    h = hashlib.sha1()
    for name in sorted(idata.observed_data.data_vars):
        arr = np.ascontiguousarray(np.asarray(idata.observed_data[name].values, dtype=float))
        h.update(name.encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def _log_likelihood_var(idata: az.InferenceData) -> str | None:
    if "log_likelihood" not in idata.groups():
        return None
    names = list(idata.log_likelihood.data_vars)
    return names[0] if len(names) == 1 else None


def group_comparable_runs(idatas: dict[str, az.InferenceData]) -> list[list[str]]:
    """Group run names whose models have log-likelihood and identical observed data."""
    groups: dict[tuple, list[str]] = {}
    for name, idata in idatas.items():
        var = _log_likelihood_var(idata)
        sig = observed_signature(idata)
        if var is None or sig is None:
            continue
        groups.setdefault((sig, var), []).append(name)
    return [names for names in groups.values() if len(names) >= 2]


def model_comparison(
    idatas: dict[str, az.InferenceData],
) -> pd.DataFrame | None:
    """
    Compare models using PSIS-LOO.

    Returns None unless there are 2+ models that all carry pointwise log-likelihood
    for the same observed data; LOO across different datasets is meaningless.
    """
    if len(idatas) < 2:
        return None
    vars_ = {_log_likelihood_var(i) for i in idatas.values()}
    sigs = {observed_signature(i) for i in idatas.values()}
    if None in vars_ or None in sigs or len(vars_) != 1 or len(sigs) != 1:
        return None
    try:
        return az.compare(dict(idatas), var_name=vars_.pop())
    except Exception:
        return None
