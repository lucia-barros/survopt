"""Elastic-net path: KKT at every lambda, safe screening, monotone descent, and
agreement with scikit-survival's CoxnetSurvivalAnalysis."""

import itertools
import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from survopt.data import load_dataset
from survopt.elasticnet import (
    elastic_net_path,
    fit_elastic_net,
    kkt_violations,
    lambda_max,
    scaled_score,
    soft_threshold,
)
from survopt.likelihood import CoxState
from survopt.newton import fit_newton
from survopt.risksets import build_risk_sets
from survopt.synthetic import simulate_cox

DATASETS = ["rossi", "gbsg2", "whas500", "veterans", "flchain"]


def standardised(name):
    data = load_dataset(name)
    Z = (data.X - data.X.mean(axis=0)) / data.X.std(axis=0)
    return data, Z


def correlated_sparse_problem(seed=1, n=80, p=60):
    beta = np.zeros(p)
    beta[:5] = [1.0, -1.0, 0.8, -0.6, 0.5]
    return simulate_cox(n, beta, rng=np.random.default_rng(seed), rho=0.9, censoring_rate=0.3)


# --- optimality on every lambda --------------------------------------------------------


@pytest.mark.parametrize("l1_ratio", [0.5, 1.0])
@pytest.mark.parametrize("name", DATASETS)
def test_kkt_conditions_hold_at_every_lambda(name, l1_ratio):
    data, Z = standardised(name)
    path = elastic_net_path(Z, data.time, data.event, l1_ratio=l1_ratio, n_lambdas=30)
    # kkt_max_violation is computed over all p coordinates (eq. 7.3) after the final
    # KKT re-check; the inner tolerance is 1e-8 in units of the scaled score.
    assert path.kkt_max_violation.max() <= 1e-6
    # Independent re-evaluation of the KKT conditions from scratch.
    rs = build_risk_sets(data.time, data.event, "breslow")
    for lam, beta in zip(path.lambdas, path.coefs, strict=True):
        score = scaled_score(CoxState.from_eta(Z @ beta, rs), Z)
        assert kkt_violations(beta, score, lam, l1_ratio).max() <= 1e-6


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_kkt_with_both_tie_methods(ties):
    data, Z = standardised("veterans")
    path = elastic_net_path(Z, data.time, data.event, l1_ratio=0.7, n_lambdas=20, ties=ties)
    assert path.kkt_max_violation.max() <= 1e-6


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 2**31 - 1), st.sampled_from([0.2, 0.5, 1.0]), st.floats(0.05, 0.9))
def test_single_fit_satisfies_kkt_on_random_problems(seed, l1_ratio, fraction):
    rng = np.random.default_rng(seed)
    n, p = int(rng.integers(10, 60)), int(rng.integers(1, 8))
    X = rng.normal(size=(n, p))
    time = rng.integers(1, 8, size=n).astype(float)
    event = rng.random(n) < 0.7
    if not event.any():
        event[0] = True
    lam = fraction * lambda_max(X, time, event, l1_ratio)
    beta = fit_elastic_net(X, time, event, lam, l1_ratio=l1_ratio, tol=1e-10)
    score = scaled_score(CoxState.from_eta(X @ beta, build_risk_sets(time, event)), X)
    assert kkt_violations(beta, score, lam, l1_ratio).max() <= 1e-7


# --- screening -------------------------------------------------------------------------


def test_strong_rule_violations_are_detected_and_do_not_change_the_path():
    data = correlated_sparse_problem(seed=2)
    kwargs = {"l1_ratio": 1.0, "n_lambdas": 15, "lambda_min_ratio": 0.1, "tol": 1e-10}
    screened = elastic_net_path(data.X, data.time, data.event, screening=True, **kwargs)
    full = elastic_net_path(data.X, data.time, data.event, screening=False, **kwargs)
    # On this correlated design with a coarse grid the strong rule's unit-slope
    # assumption fails at one lambda (measured: 1 violation); each is caught by the
    # KKT check and re-fitted, so the screened path equals the unscreened one.
    assert screened.n_strong_violations.sum() > 0
    assert screened.kkt_max_violation.max() <= 1e-8
    np.testing.assert_allclose(screened.coefs, full.coefs, atol=1e-7)


def test_strong_rule_discards_coordinates():
    data = correlated_sparse_problem()
    path = elastic_net_path(
        data.X, data.time, data.event, l1_ratio=1.0, n_lambdas=15, lambda_min_ratio=0.1
    )
    assert np.all(path.n_strong_set[1:10] < data.X.shape[1])


# --- path structure --------------------------------------------------------------------


def test_lambda_max_is_the_first_lambda_with_an_all_zero_solution():
    data, Z = standardised("whas500")
    lam_max = lambda_max(Z, data.time, data.event, l1_ratio=0.5)
    path = elastic_net_path(
        Z, data.time, data.event, l1_ratio=0.5, lambdas=[lam_max * 1.0001, lam_max * 0.99]
    )
    assert np.all(path.coefs[0] == 0)
    assert np.count_nonzero(path.coefs[1]) >= 1


def test_tiny_lasso_penalty_recovers_the_newton_solution():
    data, Z = standardised("rossi")
    newton = fit_newton(Z, data.time, data.event, ties="breslow")
    lam = 1e-9
    beta = fit_elastic_net(Z, data.time, data.event, lam, l1_ratio=1.0, tol=1e-12)
    # The lasso solution differs from the MLE by O(lam * ||H^{-1}||), here < 1e-6.
    np.testing.assert_allclose(beta, newton.coef, atol=1e-6)


def test_coordinate_descent_matches_newton_for_pure_ridge_limit():
    # With l1_ratio -> 0 the objective tends to -l/n + lam/2 ||b||^2, i.e. Newton with
    # penalty = n * lam. l1_ratio = 1e-8 makes the l1 part negligible (< 1e-9).
    data, Z = standardised("gbsg2")
    lam = 0.05
    beta = fit_elastic_net(Z, data.time, data.event, lam, l1_ratio=1e-8, tol=1e-12)
    ridge = fit_newton(Z, data.time, data.event, ties="breslow", penalty=data.n_samples * lam)
    np.testing.assert_allclose(beta, ridge.coef, atol=1e-6)


def test_objective_decreases_monotonically_at_every_update():
    data, Z = standardised("gbsg2")
    path = elastic_net_path(Z, data.time, data.event, l1_ratio=0.5, n_lambdas=20, trace_at=[5, 19])
    for trace in path.traces.values():
        assert len(trace) > 2
        # Every accepted update satisfies Armijo (eq. 7.8), except steps whose predicted
        # decrease is below 100 eps (1 + |F|), which are accepted without the test
        # (math.md §7.3); such a step can raise F by at most rounding.
        slack = 100 * np.finfo(float).eps * (1 + abs(trace[0]))
        assert all(b <= a + slack for a, b in itertools.pairwise(trace))


# --- agreement with scikit-survival ----------------------------------------------------


@pytest.mark.parametrize("l1_ratio", [0.5, 1.0])
@pytest.mark.parametrize("name", DATASETS)
def test_path_matches_scikit_survival_coxnet(name, l1_ratio):
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv

    data, Z = standardised(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = CoxnetSurvivalAnalysis(
            l1_ratio=l1_ratio, n_alphas=30, alpha_min_ratio=0.01, tol=1e-12, max_iter=1_000_000
        ).fit(Z, Surv.from_arrays(data.event, data.time))
    ours = elastic_net_path(Z, data.time, data.event, l1_ratio=l1_ratio, lambdas=ref.alphas_)
    # Same objective (math.md §7.1, Breslow ties). Measured max difference ~5e-6;
    # scikit-survival's own KKT residual at tol=1e-12 is ~5e-7 versus ~1e-9 for SurvOpt,
    # so the difference comes from its stopping rule. 5e-5 leaves a 10x margin.
    np.testing.assert_allclose(ours.coefs, ref.coef_.T, atol=5e-5)
    # Same sparsity pattern wherever the coefficients are clearly non-zero.
    clearly = np.abs(ref.coef_.T) > 1e-3
    assert np.all(ours.coefs[clearly] != 0)


# --- small pieces ----------------------------------------------------------------------


def test_soft_threshold():
    assert soft_threshold(3.0, 1.0) == 2.0
    assert soft_threshold(-3.0, 1.0) == -2.0
    assert soft_threshold(0.5, 1.0) == 0.0


def test_kkt_violation_definition():
    score = np.array([0.5, 0.05, -0.3])
    beta = np.array([0.0, 0.0, -1.0])
    lam, alpha = 0.2, 0.5  # l1 = 0.1, l2 = 0.1
    v = kkt_violations(beta, score, lam, alpha)
    np.testing.assert_allclose(v, [0.4, 0.0, abs(-0.3 + 0.1 + 0.1)])


def test_invalid_arguments():
    data, Z = standardised("rossi")
    with pytest.raises(ValueError, match="l1_ratio"):
        elastic_net_path(Z, data.time, data.event, l1_ratio=0.0)
    with pytest.raises(ValueError, match="decreasing"):
        elastic_net_path(Z, data.time, data.event, lambdas=[0.1, 0.2])
