"""Tests for cross-validation, inner tuning and bootstrap utilities (docs/math.md §12)."""

import numpy as np
import pytest

from survopt.elasticnet import elastic_net_path
from survopt.evaluation import (
    ElasticNetCV,
    bootstrap_percentile_interval,
    cv_log_likelihood_path,
    stratified_folds,
)
from survopt.likelihood import CoxState
from survopt.metrics import integrated_brier_contributions, integrated_brier_score
from survopt.model import CoxPH
from survopt.risksets import build_risk_sets
from survopt.synthetic import simulate_cox


def _data(n=200, seed=0):
    beta = np.array([0.8, -0.6, 0.0, 0.0, 0.3])
    return simulate_cox(n, beta, rng=np.random.default_rng(seed), censoring_rate=0.3)


def test_stratified_folds_partition_and_balance():
    data = _data()
    folds = stratified_folds(data.event, 5, np.random.default_rng(1))
    tests = np.concatenate([test for _, test in folds])
    assert np.array_equal(np.sort(tests), np.arange(data.time.size))
    overall = data.event.mean()
    for train, test in folds:
        assert np.intersect1d(train, test).size == 0
        assert abs(data.event[test].mean() - overall) < 0.03


def test_stratified_folds_reject_non_boolean_event():
    with pytest.raises(ValueError, match="boolean"):
        stratified_folds(np.array([0, 1, 1, 0]), 2, np.random.default_rng(0))


def test_stratified_folds_are_seeded():
    data = _data()
    a = stratified_folds(data.event, 5, np.random.default_rng(3))
    b = stratified_folds(data.event, 5, np.random.default_rng(3))
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))


def test_cv_log_likelihood_matches_direct_definition():
    data = _data(n=120)
    Z = (data.X - data.X.mean(0)) / data.X.std(0)
    lambdas = np.array([0.2, 0.05, 0.01])
    cvl = cv_log_likelihood_path(
        Z, data.time, data.event, lambdas, 0.5, "breslow", 3, np.random.default_rng(4)
    )
    # Recompute sum_k [l(beta_-k) - l_-k(beta_-k)] by hand with the same folds.
    expected = np.zeros(3)
    rs_full = build_risk_sets(data.time, data.event, "breslow")
    for train, _ in stratified_folds(data.event, 3, np.random.default_rng(4)):
        path = elastic_net_path(
            Z[train], data.time[train], data.event[train], l1_ratio=0.5, lambdas=lambdas, tol=1e-7
        )
        rs_train = build_risk_sets(data.time[train], data.event[train], "breslow")
        for i, beta in enumerate(path.coefs):
            expected[i] += (
                CoxState.from_eta(Z @ beta, rs_full).loglik
                - CoxState.from_eta(Z[train] @ beta, rs_train).loglik
            )
    np.testing.assert_allclose(cvl, expected, rtol=1e-12)
    assert np.all(cvl < 0)


def test_elastic_net_cv_picks_grid_value_and_predicts():
    data = _data(n=300)
    model = ElasticNetCV(n_lambdas=10, seed=0).fit(data.X, data.time, data.event)
    assert model.lambda_ in model.lambdas_
    assert model.lambda_ == model.lambdas_[np.argmax(model.cv_loglik_)]
    # The selected model keeps the two strongest true effects.
    assert np.all(model.coef_[:2] != 0)
    assert np.sign(model.coef_[0]) == 1 and np.sign(model.coef_[1]) == -1
    risk = model.predict(data.X)
    assert risk.shape == (300,)
    surv = model.predict_survival(data.X[:3], np.array([0.1, 0.5]))
    assert surv.shape == (3, 2) and np.all((surv > 0) & (surv <= 1))


def test_elastic_net_cv_uses_only_given_data():
    data = _data(n=200)
    a = ElasticNetCV(n_lambdas=8, seed=1).fit(data.X[:150], data.time[:150], data.event[:150])
    b = ElasticNetCV(n_lambdas=8, seed=1).fit(data.X[:150], data.time[:150], data.event[:150])
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_ibs_contributions_average_to_ibs():
    data = _data(n=300, seed=5)
    train, test = np.arange(200), np.arange(200, 300)
    model = CoxPH().fit(data.X[train], data.time[train], data.event[train])
    keep = test[data.time[test] < data.time[train].max()]
    times = np.quantile(data.time[keep], np.linspace(0.1, 0.8, 15))
    surv = model.predict_survival(data.X[keep], times)
    args = (data.time[train], data.event[train], data.time[keep], data.event[keep], surv, times)
    contributions = integrated_brier_contributions(*args)
    assert contributions.shape == (keep.size,)
    assert np.all(contributions >= 0)
    np.testing.assert_allclose(contributions.mean(), integrated_brier_score(*args), rtol=1e-12)


def test_bootstrap_interval_covers_mean_and_counts_failures():
    values = np.random.default_rng(0).normal(size=400)

    def statistic(index):
        if index[0] == 0:
            raise ValueError("deliberate failure")
        return float(values[index].mean())

    lower, upper, failed = bootstrap_percentile_interval(
        statistic, values.size, np.random.default_rng(1), n_boot=500
    )
    assert lower < values.mean() < upper
    # Standard error of the mean is 1/20, so the 95% interval is about 0.2 wide.
    assert 0.15 < upper - lower < 0.25
    assert 0 <= failed < 10


def test_bootstrap_vector_statistic_matches_scalar_runs():
    values = np.random.default_rng(2).normal(size=100)
    lower, upper, _ = bootstrap_percentile_interval(
        lambda i: [values[i].mean(), values[i].std()], 100, np.random.default_rng(3), n_boot=200
    )
    lo_mean, up_mean, _ = bootstrap_percentile_interval(
        lambda i: values[i].mean(), 100, np.random.default_rng(3), n_boot=200
    )
    assert lower.shape == (2,)
    np.testing.assert_allclose([lower[0], upper[0]], [lo_mean, up_mean], rtol=1e-14)


def test_bootstrap_raises_when_every_resample_fails():
    def statistic(index):
        raise ValueError("always")

    with pytest.raises(ValueError, match="every"):
        bootstrap_percentile_interval(statistic, 10, np.random.default_rng(0), n_boot=5)
