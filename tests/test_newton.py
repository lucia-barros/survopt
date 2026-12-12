"""Newton–Raphson: optimality, agreement with lifelines and scikit-survival,
quadratic convergence and separation handling."""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

from survopt.data import load_dataset
from survopt.likelihood import CoxState
from survopt.newton import (
    ConvergenceWarning,
    SingularHessianError,
    fit_newton,
    separation_certificate,
)
from survopt.risksets import build_risk_sets
from survopt.synthetic import simulate_cox

DATASETS = ["rossi", "gbsg2", "whas500", "veterans", "flchain"]


def lifelines_fit(data, penalizer):
    from lifelines import CoxPHFitter

    frame = pd.DataFrame(data.X, columns=[f"x{j}" for j in range(data.n_features)])
    frame["T"], frame["E"] = data.time, data.event
    # precision=1e-12 makes lifelines iterate to (near) machine precision, so the
    # remaining differences measure agreement of the optima, not stopping rules.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CoxPHFitter(penalizer=penalizer).fit(
            frame, "T", "E", fit_options={"precision": 1e-12}
        )


# --- optimality ------------------------------------------------------------------------


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize("penalty", [0.0, 5.0])
@pytest.mark.parametrize("name", DATASETS)
def test_solution_satisfies_first_order_condition(name, ties, penalty):
    data = load_dataset(name)
    result = fit_newton(data.X, data.time, data.event, ties=ties, penalty=penalty)
    assert result.converged
    # Affine-invariant check: the Newton decrement g' H^{-1} g (math.md eq. 6.2) is
    # the squared gradient norm in the metric of the Hessian; it must be ~0.
    decrement_sq = result.gradient @ result.covariance @ result.gradient
    assert decrement_sq <= 1e-9
    # Scale-dependent check: |gradient_j| * se_j is the change in objective per
    # standard error of beta_j; it must be negligible.
    assert np.max(np.abs(result.gradient) * result.standard_errors) <= 1e-5
    # Consistency with an independent re-evaluation at the solution.
    rs = build_risk_sets(data.time, data.event, ties)
    state = CoxState.from_eta(data.X @ result.coef, rs)
    assert result.loglik == pytest.approx(state.loglik, rel=1e-14)


# --- agreement with lifelines (Efron ties) ---------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_unpenalised_fit_matches_lifelines(name):
    data = load_dataset(name)
    ours = fit_newton(data.X, data.time, data.event, ties="efron")
    ref = lifelines_fit(data, 0.0)
    # Both optimisers reach the same maximiser to ~1e-8 (measured); 1e-6 relative
    # tolerance allows for BLAS/platform rounding differences.
    np.testing.assert_allclose(ours.coef, ref.params_.to_numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(
        ours.standard_errors, ref.standard_errors_.to_numpy(), rtol=1e-6, atol=1e-10
    )
    assert ours.loglik == pytest.approx(ref.log_likelihood_, rel=1e-10, abs=1e-8)


@pytest.mark.parametrize("name", DATASETS)
def test_ridge_fit_matches_lifelines(name):
    data = load_dataset(name)
    penalizer = 0.1
    # lifelines standardises with std(ddof=1) and penalises n * penalizer / 2 * ||b||^2
    # on the standardised scale (math.md §6.1).
    mean, sd = data.X.mean(axis=0), data.X.std(axis=0, ddof=1)
    Z = (data.X - mean) / sd
    ours = fit_newton(Z, data.time, data.event, ties="efron", penalty=penalizer * data.n_samples)
    ref = lifelines_fit(data, penalizer)
    np.testing.assert_allclose(ours.coef / sd, ref.params_.to_numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(
        ours.standard_errors / sd, ref.standard_errors_.to_numpy(), rtol=1e-6, atol=1e-10
    )


# --- agreement with scikit-survival (both tie methods) ---------------------------------


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize("alpha", [0.0, 10.0])
@pytest.mark.parametrize("name", ["gbsg2", "whas500", "veterans"])
def test_fit_matches_scikit_survival(name, ties, alpha):
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv

    data = load_dataset(name)
    y = Surv.from_arrays(data.event, data.time)
    ref = CoxPHSurvivalAnalysis(alpha=alpha, ties=ties, n_iter=200, tol=1e-12).fit(data.X, y)
    ours = fit_newton(data.X, data.time, data.event, ties=ties, penalty=alpha)
    # scikit-survival's objective is -l/n + alpha/(2n) ||b||^2: same minimiser.
    np.testing.assert_allclose(ours.coef, ref.coef_, rtol=1e-6, atol=1e-8)


# --- convergence behaviour -------------------------------------------------------------


@pytest.mark.parametrize("name", DATASETS)
def test_convergence_is_quadratic_near_the_optimum(name):
    data = load_dataset(name)
    result = fit_newton(data.X, data.time, data.event, tol=1e-20, gradient_tol=0.0)
    d = np.array([h.newton_decrement_sq for h in result.history])
    steps = np.array([h.step_size for h in result.history])
    local = np.flatnonzero(d[:-1] < 0.1)
    assert local.size >= 2, "need at least two iterations in the local phase"
    for t in local:
        if d[t] < 1e-10:
            # d_t^2 < 1e-20 is below the rounding noise of the decrement, which is a
            # difference of O(1)-sized quantities computed in float64.
            continue
        # Quadratic convergence of the decrement: d_{t+1} <= C d_t^2. On these data C is
        # ~1e-2 (measured); C = 1 is a loose bound that linear convergence would violate.
        assert d[t + 1] <= d[t] ** 2
        assert steps[t] == 1.0  # full Newton steps are accepted in the local phase


def test_objective_decreases_monotonically():
    data = load_dataset("whas500")
    result = fit_newton(data.X, data.time, data.event)
    values = [h.objective for h in result.history]
    assert all(b <= a for a, b in itertools.pairwise(values))


def test_warm_start_from_the_solution_stops_immediately():
    data = load_dataset("rossi")
    first = fit_newton(data.X, data.time, data.event)
    second = fit_newton(data.X, data.time, data.event, beta0=first.coef)
    assert second.n_iter == 0
    np.testing.assert_array_equal(second.coef, first.coef)


# --- failure modes ---------------------------------------------------------------------


def separated_data():
    # Every subject with x = 1 dies before anyone with x = 0 leaves the study:
    # the likelihood increases monotonically in beta (math.md §3.4).
    time = np.arange(1.0, 21.0)
    x = np.r_[np.ones(10), np.zeros(10)]
    noise = np.random.default_rng(0).normal(size=20)
    event = np.r_[np.ones(10, bool), np.array([1, 0] * 5, bool)]
    return np.column_stack([x, noise]), time, event


def test_separation_is_detected_and_warned():
    X, time, event = separated_data()
    with pytest.warns(ConvergenceWarning, match="separation_suspected"):
        result = fit_newton(X, time, event)
    assert result.status == "separation_suspected"
    assert result.coef[0] > 5  # moving off to +infinity along the first coordinate
    separated, direction = separation_certificate(X, time, event)
    assert separated and direction[0] > 0


def test_separation_certificate_is_negative_on_regular_data():
    data = simulate_cox(80, np.array([0.5, -0.5]), rng=np.random.default_rng(3))
    separated, _ = separation_certificate(data.X, data.time, data.event)
    assert not separated


def test_ridge_penalty_restores_a_finite_solution_under_separation():
    X, time, event = separated_data()
    result = fit_newton(X, time, event, penalty=1.0)
    assert result.converged and np.all(np.isfinite(result.coef))


def test_constant_column_gives_a_clear_error():
    data = load_dataset("rossi")
    X = np.column_stack([data.X, np.ones(data.n_samples)])
    with pytest.raises(SingularHessianError, match="constant or collinear"):
        fit_newton(X, data.time, data.event)


def test_max_iter_is_reported():
    data = load_dataset("gbsg2")
    with pytest.warns(ConvergenceWarning, match="max_iter"):
        result = fit_newton(data.X, data.time, data.event, max_iter=1)
    assert result.status == "max_iter"


def test_negative_penalty_is_rejected():
    data = load_dataset("rossi")
    with pytest.raises(ValueError, match="non-negative"):
        fit_newton(data.X, data.time, data.event, penalty=-1.0)
