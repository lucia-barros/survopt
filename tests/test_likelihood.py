"""Partial likelihood, gradient and Hessian: oracle, finite differences, invariants."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from survopt.likelihood import CoxState, gradient, hessian, log_likelihood
from survopt.risksets import build_risk_sets
from tests import oracles

TIES = ["breslow", "efron"]


def random_problem(seed, n=25, p=3, n_times=4, event_rate=0.7):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    time = rng.integers(1, n_times + 1, size=n).astype(float)  # heavy ties
    event = rng.random(n) < event_rate
    beta = rng.normal(scale=0.5, size=p)
    return beta, X, time, event


# --- agreement with the naive oracle ---------------------------------------------------


@pytest.mark.parametrize("ties", TIES)
@pytest.mark.parametrize("seed", range(20))
def test_matches_oracle_on_random_tied_data(ties, seed):
    beta, X, time, event = random_problem(seed)
    args = (beta, X, time, event, ties)
    # rtol 1e-10: both are float64 evaluations of the same expression in different
    # summation orders; differences are a few hundred ulps at most.
    np.testing.assert_allclose(log_likelihood(*args), oracles.log_likelihood(*args), rtol=1e-10)
    np.testing.assert_allclose(gradient(*args), oracles.gradient(*args), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hessian(*args), oracles.hessian(*args), rtol=1e-10, atol=1e-12)


EDGE_CASES = {
    "all_tied_events": (np.full(6, 2.0), np.ones(6, bool)),
    "all_tied_mixed": (np.full(6, 2.0), np.array([1, 0, 1, 0, 1, 1], bool)),
    "no_ties": (np.arange(1.0, 7.0), np.array([1, 1, 0, 1, 0, 1], bool)),
    "single_event": (np.array([3.0, 1.0, 2.0, 5.0, 4.0, 6.0]), np.array([0, 0, 1, 0, 0, 0], bool)),
}


@pytest.mark.parametrize("ties", TIES)
@pytest.mark.parametrize("case", sorted(EDGE_CASES))
def test_matches_oracle_on_edge_cases(ties, case):
    time, event = EDGE_CASES[case]
    rng = np.random.default_rng(3)
    X = rng.normal(size=(time.shape[0], 2))
    beta = np.array([0.3, -0.7])
    args = (beta, X, time, event, ties)
    np.testing.assert_allclose(log_likelihood(*args), oracles.log_likelihood(*args), rtol=1e-12)
    np.testing.assert_allclose(gradient(*args), oracles.gradient(*args), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(hessian(*args), oracles.hessian(*args), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("ties", TIES)
def test_all_censored_gives_zero_likelihood_and_derivatives(ties):
    X = np.ones((4, 2))
    time, event = np.array([1.0, 2.0, 2.0, 3.0]), np.zeros(4, bool)
    beta = np.array([1.0, -1.0])
    assert log_likelihood(beta, X, time, event, ties) == 0.0
    np.testing.assert_array_equal(gradient(beta, X, time, event, ties), 0.0)
    np.testing.assert_array_equal(hessian(beta, X, time, event, ties), 0.0)


def test_breslow_and_efron_coincide_without_ties():
    beta, X, _, event = random_problem(5)
    time = np.arange(1.0, X.shape[0] + 1.0)
    for f in (log_likelihood, gradient, hessian):
        np.testing.assert_allclose(
            f(beta, X, time, event, "breslow"), f(beta, X, time, event, "efron"), rtol=1e-13
        )


def test_hand_computed_value():
    # Two subjects, one covariate, distinct times; subject 0 fails first:
    # l(b) = b*x0 - log(e^{b x0} + e^{b x1}).
    X = np.array([[1.0], [0.0]])
    time, event = np.array([1.0, 2.0]), np.array([True, False])
    b = 0.4
    expected = b - np.log(np.exp(b) + 1.0)
    assert log_likelihood([b], X, time, event) == pytest.approx(expected, rel=1e-15)


def test_efron_hand_computed_value():
    # Two tied deaths at t=1 among three at risk, beta = 0 so every w = 1:
    # Efron: -log(3) - log(3 - 1/2 * 2) = -log 3 - log 2;  Breslow: -2 log 3.
    X = np.zeros((3, 1))
    time, event = np.array([1.0, 1.0, 2.0]), np.array([True, True, False])
    assert log_likelihood([0.0], X, time, event, "efron") == pytest.approx(-np.log(6.0))
    assert log_likelihood([0.0], X, time, event, "breslow") == pytest.approx(-2 * np.log(3.0))


# --- finite differences ----------------------------------------------------------------


def central_difference(f, x, h):
    out = []
    for j in range(x.shape[0]):
        e = np.zeros_like(x)
        e[j] = h
        out.append((f(x + e) - f(x - e)) / (2 * h))
    return np.array(out)


problem = st.integers(2, 30).flatmap(
    lambda n: st.tuples(
        st.integers(1, 4),  # p
        st.just(n),
        st.integers(0, 2**31 - 1),  # seed for X, times, events, beta
        st.integers(1, 6),  # number of distinct time values (small = heavy ties)
    )
)


@settings(max_examples=150, deadline=None)
@given(problem, st.sampled_from(TIES))
def test_gradient_and_hessian_match_central_differences(params, ties):
    p, n, seed, n_times = params
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    time = rng.integers(1, n_times + 1, size=n).astype(float)
    event = rng.random(n) < 0.7
    beta = rng.uniform(-1, 1, size=p)
    rs = build_risk_sets(time, event, ties)

    def loglik(b):
        return CoxState.from_eta(X @ b, rs).loglik

    def score(b):
        return CoxState.from_eta(X @ b, rs).gradient(X)

    state = CoxState.from_eta(X @ beta, rs)
    # Central differences have truncation error O(h^2 * |f'''|) and rounding error
    # O(eps * |f| / h). With h = 1e-5, |X| = O(1) and |l| <= O(n log n), both are
    # below ~1e-8; the tolerance 1e-6 (absolute, scaled by problem size) leaves margin.
    h = 1e-5
    scale = 1.0 + abs(state.loglik)
    np.testing.assert_allclose(
        state.gradient(X), central_difference(loglik, beta, h), atol=1e-6 * scale
    )
    H_fd = central_difference(score, beta, h)  # row j = d score / d beta_j
    np.testing.assert_allclose(state.hessian(X), H_fd, atol=1e-6 * scale)


# --- invariants ------------------------------------------------------------------------


@pytest.mark.parametrize("ties", TIES)
def test_hessian_is_negative_semidefinite_and_symmetric(ties):
    for seed in range(10):
        beta, X, time, event = random_problem(seed, n=40, p=4)
        H = hessian(beta, X, time, event, ties)
        np.testing.assert_array_equal(H, H.T)
        assert np.linalg.eigvalsh(H).max() <= 1e-10


@pytest.mark.parametrize("ties", TIES)
def test_diagonal_and_coordinate_derivatives_match_full_hessian(ties):
    beta, X, time, event = random_problem(11, n=40, p=4)
    rs = build_risk_sets(time, event, ties)
    state = CoxState.from_eta(X @ beta, rs)
    H, g = state.hessian(X), state.gradient(X)
    np.testing.assert_allclose(state.hessian_diagonal(X), np.diag(H), rtol=1e-12, atol=1e-12)
    for j in range(X.shape[1]):
        gj, hjj = state.coordinate_derivatives(X[:, j])
        assert gj == pytest.approx(g[j], rel=1e-12, abs=1e-12)
        assert hjj == pytest.approx(H[j, j], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("ties", TIES)
def test_large_linear_predictor_does_not_overflow(ties):
    # exp(800) overflows float64; the shifted evaluation (math.md eq. 4.7) must not.
    beta, X, time, event = random_problem(2)
    rs = build_risk_sets(time, event, ties)
    base = CoxState.from_eta(X @ beta, rs)
    shifted = CoxState.from_eta(X @ beta + 800.0, rs)
    # Adding a constant to eta leaves the partial likelihood unchanged (h0 absorbs it).
    assert shifted.loglik == pytest.approx(base.loglik, rel=1e-12)
    np.testing.assert_allclose(shifted.gradient(X), base.gradient(X), rtol=1e-10, atol=1e-12)


def test_breslow_residuals_are_martingale_residuals():
    # For Breslow, w_i a_i = Lambda0_hat(y_i) exp(eta_i) with the Breslow estimator.
    beta, X, time, event = random_problem(4)
    rs = build_risk_sets(time, event, "breslow")
    state = CoxState.from_eta(X @ beta, rs)
    w = np.exp(X @ beta)
    taus = np.unique(time[event])
    jumps = np.array([event[time == t].sum() / w[time >= t].sum() for t in taus])
    cumhaz = np.array([jumps[taus <= y].sum() for y in time])
    np.testing.assert_allclose(state.residual, event - cumhaz * w, rtol=1e-12, atol=1e-12)


def test_invalid_beta_is_rejected():
    beta, X, time, event = random_problem(0)
    with pytest.raises(ValueError, match="beta has length"):
        log_likelihood(beta[:-1], X, time, event)
