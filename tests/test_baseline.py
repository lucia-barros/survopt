"""Breslow baseline hazard and survival curves against scikit-survival and lifelines."""

import warnings

import numpy as np
import pandas as pd
import pytest

from survopt.baseline import breslow_estimator
from survopt.data import load_dataset
from survopt.model import CoxPH, ElasticNetCox

DATASETS = ["rossi", "gbsg2", "whas500", "veterans"]


def test_hand_example():
    # Walkthrough example: w = [2, 1, 1, 2, 2]; S0 = 8 at t = 2 (2 deaths), 3 at t = 4.
    time = np.array([4.0, 2.0, 6.0, 2.0, 2.0])
    event = np.array([True, True, False, False, True])
    eta = np.log([2.0, 1.0, 1.0, 2.0, 2.0])
    base = breslow_estimator(eta, time, event)
    np.testing.assert_allclose(base.event_times, [2.0, 4.0])
    np.testing.assert_allclose(base.cumulative_hazard, [2 / 8, 2 / 8 + 1 / 3], rtol=1e-15)
    np.testing.assert_allclose(
        base([1.0, 2.0, 3.0, 4.0, 10.0]), [0, 0.25, 0.25, 0.25 + 1 / 3, 0.25 + 1 / 3]
    )


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize("name", DATASETS)
def test_baseline_matches_scikit_survival(name, ties):
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv

    data = load_dataset(name)
    ref = CoxPHSurvivalAnalysis(ties=ties, tol=1e-12, n_iter=200).fit(
        data.X, Surv.from_arrays(data.event, data.time)
    )
    # Same coefficients in -> same baseline out (isolates the estimator from the fit).
    ours = breslow_estimator(data.X @ ref.coef_, data.time, data.event)
    ref_fn = ref._baseline_model.cum_baseline_hazard_
    np.testing.assert_allclose(ours(ref_fn.x), ref_fn.y, rtol=1e-10)
    # End-to-end: our own fit and survival predictions on a grid inside follow-up.
    model = CoxPH(ties=ties).fit(data.X, data.time, data.event)
    grid = np.quantile(data.time, [0.1, 0.3, 0.5, 0.7, 0.9])
    ref_surv = np.array([fn(grid) for fn in ref.predict_survival_function(data.X[:50])])
    # The coefficients agree to ~1e-8 (tests/test_newton.py); survival is a smooth
    # function of them, so 1e-6 absolute is a loose bound.
    np.testing.assert_allclose(model.predict_survival(data.X[:50], grid), ref_surv, atol=1e-6)


@pytest.mark.parametrize("name", DATASETS)
def test_baseline_matches_lifelines(name):
    from lifelines import CoxPHFitter

    data = load_dataset(name)
    frame = pd.DataFrame(data.X, columns=[f"x{j}" for j in range(data.n_features)])
    frame["T"], frame["E"] = data.time, data.event
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = CoxPHFitter().fit(frame, "T", "E", fit_options={"precision": 1e-12})
    model = CoxPH(ties="efron").fit(data.X, data.time, data.event)
    # lifelines reports the baseline at the covariate mean (math.md §9).
    shift = np.exp(data.X.mean(axis=0) @ model.coef_)
    ref_base = ref.baseline_cumulative_hazard_
    np.testing.assert_allclose(
        model.baseline_(ref_base.index.to_numpy()) * shift, ref_base.iloc[:, 0], rtol=1e-6
    )
    # lifelines interpolates the cumulative hazard linearly between event times,
    # whereas the Breslow estimator is a step function; compare at event times.
    event_times = np.unique(data.time[data.event])
    grid = event_times[np.linspace(0, event_times.size - 1, 5).astype(int)]
    ref_surv = ref.predict_survival_function(frame.iloc[:30], times=grid).to_numpy().T
    np.testing.assert_allclose(model.predict_survival(data.X[:30], grid), ref_surv, atol=1e-6)


def test_survival_curves_are_valid_probabilities():
    data = load_dataset("whas500")
    model = CoxPH().fit(data.X, data.time, data.event)
    grid = np.linspace(0, data.time.max() * 1.2, 50)
    surv = model.predict_survival(data.X, grid)
    assert np.all((surv >= 0) & (surv <= 1))
    assert np.all(np.diff(surv, axis=1) <= 0)  # non-increasing in t
    np.testing.assert_array_equal(surv[:, 0], 1.0)


def test_shift_of_linear_predictor_does_not_change_predictions():
    data = load_dataset("rossi")
    eta = data.X @ CoxPH().fit(data.X, data.time, data.event).coef_
    a = breslow_estimator(eta, data.time, data.event)
    b = breslow_estimator(eta + 900.0, data.time, data.event)  # exp(900) overflows
    grid = np.array([10.0, 30.0, 50.0])
    np.testing.assert_allclose(a.survival(eta, grid), b.survival(eta + 900.0, grid), rtol=1e-10)


def test_elastic_net_model_predicts_on_original_scale():
    data = load_dataset("gbsg2")
    model = ElasticNetCox(lam=0.01, l1_ratio=0.5).fit(data.X, data.time, data.event)
    assert model.path_.kkt_max_violation.max() <= 1e-6
    mean, scale = data.X.mean(axis=0), data.X.std(axis=0)
    np.testing.assert_allclose(
        model.predict(data.X) - model.predict(mean[None, :]),
        ((data.X - mean) / scale) @ (model.coef_ * scale),
        atol=1e-10,
    )


def test_unfitted_model_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        CoxPH().predict(np.zeros((1, 2)))
