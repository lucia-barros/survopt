"""Schoenfeld residuals and the proportional-hazards test against lifelines."""

import warnings

import numpy as np
import pandas as pd
import pytest

from survopt.data import load_dataset
from survopt.newton import fit_newton
from survopt.residuals import proportional_hazards_test, schoenfeld_residuals
from survopt.synthetic import simulate_cox

DATASETS = ["rossi", "gbsg2", "whas500", "veterans"]


def lifelines_fit(data):
    from lifelines import CoxPHFitter

    columns = [f"x{j}" for j in range(data.n_features)]
    frame = pd.DataFrame(data.X, columns=columns)
    frame["T"], frame["E"] = data.time, data.event
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = CoxPHFitter().fit(frame, "T", "E", fit_options={"precision": 1e-12})
    return ref, frame, columns


@pytest.mark.parametrize("name", DATASETS)
def test_schoenfeld_residuals_match_lifelines(name):
    data = load_dataset(name)
    ref, frame, columns = lifelines_fit(data)
    fit = fit_newton(data.X, data.time, data.event, ties="efron")
    events, residuals = schoenfeld_residuals(data.X, data.time, data.event, fit.coef)
    ref_res = ref.compute_residuals(frame, "schoenfeld")[columns].sort_index()
    ours = pd.DataFrame(residuals, index=events).sort_index()
    np.testing.assert_array_equal(ours.index, ref_res.index)
    # Coefficients agree to ~1e-8; residuals are smooth in them.
    np.testing.assert_allclose(ours.to_numpy(), ref_res.to_numpy(), atol=1e-6)


@pytest.mark.parametrize("name", DATASETS)
def test_ph_test_matches_lifelines(name):
    from lifelines.statistics import proportional_hazard_test

    data = load_dataset(name)
    ref, frame, columns = lifelines_fit(data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref_test = proportional_hazard_test(ref, frame, time_transform="rank").summary
    fit = fit_newton(data.X, data.time, data.event, ties="efron")
    ours = proportional_hazards_test(data.X, data.time, data.event, fit)
    # lifelines sorts the summary by covariate name; align by name.
    np.testing.assert_allclose(ours.statistic, ref_test.loc[columns, "test_statistic"], rtol=1e-5)
    np.testing.assert_allclose(ours.p_value, ref_test.loc[columns, "p"], rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_residuals_sum_to_the_score(ties):
    data = load_dataset("veterans")
    fit = fit_newton(data.X, data.time, data.event, ties=ties)
    _, residuals = schoenfeld_residuals(data.X, data.time, data.event, fit.coef, ties)
    # sum_i r_i = grad l(beta) (math.md §11), which is ~0 at the MLE.
    np.testing.assert_allclose(residuals.sum(axis=0), -fit.gradient, atol=1e-9)
    assert np.abs(residuals.sum(axis=0)).max() < 1e-5


def test_ph_test_detects_a_time_varying_effect():
    # x has hazard ratio e^1 before t = 1 and e^-1 after: proportional hazards fails.
    rng = np.random.default_rng(0)
    n = 2000
    x = rng.normal(size=n)
    # Piecewise exponential by inversion of H(t) = t e^{x} (t < 1), e^{x} + (t-1) e^{-x}.
    e = rng.standard_exponential(n)
    t_early = e * np.exp(-x)
    t_late = 1.0 + (e - np.exp(x)) * np.exp(x)
    time = np.where(t_early < 1.0, t_early, t_late)
    event = np.ones(n, bool)
    X = x[:, None]
    result = proportional_hazards_test(X, time, event, fit_newton(X, time, event))
    assert result.p_value[0] < 1e-6


def test_ph_test_is_calibrated_under_proportional_hazards():
    # Under H0 the p-value is approximately uniform; check it is not systematically tiny.
    p_values = []
    for seed in range(40):
        data = simulate_cox(300, np.array([0.7]), rng=np.random.default_rng(seed))
        fit = fit_newton(data.X, data.time, data.event)
        p_values.append(proportional_hazards_test(data.X, data.time, data.event, fit).p_value[0])
    # P(at least 8 of 40 below 0.05 | uniform) ~ 0.001.
    assert np.sum(np.array(p_values) < 0.05) < 8
