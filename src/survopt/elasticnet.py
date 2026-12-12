"""Elastic-net Cox regression by cyclic coordinate descent, with a regularisation path.

Minimises, for each ``lam`` on a decreasing grid (docs/math.md eq. 7.1),

    F(beta) = -l(beta) / n + lam * (1 - alpha) / 2 * ||beta||_2^2 + lam * alpha * ||beta||_1,

where ``alpha = l1_ratio``. Each coordinate takes a one-dimensional proximal Newton
step with exact curvature (eq. 7.6) followed by an Armijo line search (eq. 7.8),
which makes every accepted update decrease F (math.md §7.3). Along the path the
solution at the previous ``lam`` is the warm start, the sequential strong rule
(eq. 8.1) restricts the work to a candidate set, and the KKT conditions (eq. 7.2)
are checked on *all* coordinates after each solve; violators are added and the
problem re-solved, so screening never changes the answer (math.md §8).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_coefficients, check_survival_data
from survopt.likelihood import CoxState
from survopt.newton import ConvergenceWarning
from survopt.risksets import RiskSets, Ties, build_risk_sets


def soft_threshold(u: float, gamma: float) -> float:
    """``S(u, gamma) = sign(u) * max(|u| - gamma, 0)``."""
    if u > gamma:
        return u - gamma
    if u < -gamma:
        return u + gamma
    return 0.0


@dataclass
class _Problem:
    """Data and penalty of one elastic-net problem (internal)."""

    X: NDArray[np.float64]
    rs: RiskSets
    lam: float
    l1_ratio: float

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def l1(self) -> float:
        return self.lam * self.l1_ratio

    @property
    def l2(self) -> float:
        return self.lam * (1.0 - self.l1_ratio)

    def objective(self, state: CoxState, beta: NDArray[np.float64]) -> float:
        """F(beta) of eq. (7.1), using the log-likelihood stored in ``state``."""
        return (
            -state.loglik / self.n
            + 0.5 * self.l2 * float(beta @ beta)
            + self.l1 * float(np.abs(beta).sum())
        )


def scaled_score(state: CoxState, X: NDArray[np.float64]) -> NDArray[np.float64]:
    """``s(beta) = grad l(beta) / n`` (math.md §7.2), shape (p,)."""
    return state.gradient(X) / X.shape[0]


def kkt_violations(
    beta: NDArray[np.float64], score: NDArray[np.float64], lam: float, l1_ratio: float
) -> NDArray[np.float64]:
    """Per-coordinate violation of the optimality conditions, eq. (7.3).

    Parameters
    ----------
    beta : ndarray, shape (p,)
    score : ndarray, shape (p,)
        Scaled score ``s(beta)`` at ``beta``.
    lam, l1_ratio : float

    Returns
    -------
    ndarray, shape (p,): zero for every coordinate that satisfies eq. (7.2).
    """
    l1, l2 = lam * l1_ratio, lam * (1.0 - l1_ratio)
    nonzero = beta != 0
    violation = np.maximum(np.abs(score) - l1, 0.0)
    violation[nonzero] = np.abs(score[nonzero] - l2 * beta[nonzero] - l1 * np.sign(beta[nonzero]))
    return violation


@dataclass
class _CDState:
    beta: NDArray[np.float64]
    state: CoxState
    value: float
    n_updates: int = 0
    n_backtracks: int = 0
    trace: list[float] | None = None


def _update_coordinate(j: int, prob: _Problem, cd: _CDState, armijo: float) -> float:
    """One proximal-Newton coordinate step (eqs. 7.5–7.8). Returns ``h_j * |change|``."""
    x_j = prob.X[:, j]
    beta_j = cd.beta[j]
    n = prob.n
    if beta_j == 0.0:
        # Cheap screen: if the coordinate's KKT condition already holds at zero the
        # soft-threshold step is exactly zero (eq. 7.6 with beta_j = 0); skip h_j.
        g_raw = float(x_j @ cd.state.residual)
        if abs(g_raw / n) <= prob.l1:
            return 0.0
    g_raw, h_raw = cd.state.coordinate_derivatives(x_j)
    gradient = -g_raw / n + prob.l2 * beta_j  # g_j'(beta_j), eq. (7.5)
    curvature = -h_raw / n + prob.l2  # h_j, eq. (7.5)
    if curvature <= 1e-14:
        # beta_j does not affect the likelihood (math.md §7.3): set it to zero.
        target = 0.0
    else:
        target = soft_threshold(curvature * beta_j - gradient, prob.l1) / curvature  # eq. (7.6)
    step = target - beta_j
    if step == 0.0:
        return 0.0
    # eq. (7.7): predicted decrease of the model, <= -h_j * step^2 < 0.
    delta = gradient * step + prob.l1 * (abs(target) - abs(beta_j))
    # F is only known to ~eps*|F|. If the model predicts a smaller decrease, Armijo
    # cannot tell success from failure; the 1-D problem is convex and the step is a
    # Newton step at the bottom of it, so it is taken in full (math.md §7.3).
    below_rounding = -delta <= 100.0 * np.finfo(float).eps * (1.0 + abs(cd.value))
    t = 1.0
    while True:
        new_beta_j = beta_j + t * step
        new_state = CoxState.from_eta(cd.state.eta + (new_beta_j - beta_j) * x_j, prob.rs)
        new_value = (
            cd.value
            - (new_state.loglik - cd.state.loglik) / n
            + 0.5 * prob.l2 * (new_beta_j**2 - beta_j**2)
            + prob.l1 * (abs(new_beta_j) - abs(beta_j))
        )
        if below_rounding or new_value <= cd.value + armijo * t * delta:  # eq. (7.8)
            break
        t *= 0.5
        cd.n_backtracks += 1
        if t < 1e-10:
            return 0.0  # no representable decrease along this coordinate
    cd.beta[j] = new_beta_j
    cd.state, cd.value = new_state, new_value
    cd.n_updates += 1
    if cd.trace is not None:
        cd.trace.append(new_value)
    return max(curvature, 0.0) * abs(new_beta_j - beta_j)


def _sweep(indices, prob: _Problem, cd: _CDState, armijo: float) -> float:
    largest = 0.0
    for j in indices:
        largest = max(largest, _update_coordinate(int(j), prob, cd, armijo))
    return largest


def _solve(
    prob: _Problem,
    cd: _CDState,
    candidates: NDArray[np.intp],
    tol: float,
    max_cycles: int,
    armijo: float,
) -> tuple[int, bool]:
    """Coordinate descent restricted to ``candidates`` (glmnet's active-set strategy).

    A full sweep over the candidates is followed by sweeps over the currently
    non-zero coordinates until they settle; the loop ends when a full sweep changes
    no coordinate by more than ``tol`` in the units ``h_j * |change|`` (math.md
    §7.3). Returns the number of sweeps and whether that criterion was met.
    """
    cycles = 0
    while cycles < max_cycles:
        change = _sweep(candidates, prob, cd, armijo)
        cycles += 1
        if change <= tol:
            return cycles, True
        while cycles < max_cycles:
            active = candidates[cd.beta[candidates] != 0]
            change = _sweep(active, prob, cd, armijo)
            cycles += 1
            if change <= tol:
                break
    return cycles, False


@dataclass(frozen=True)
class PathResult:
    """Output of :func:`elastic_net_path`.

    Attributes
    ----------
    lambdas : ndarray, shape (L,)
        Decreasing penalty values.
    coefs : ndarray, shape (L, p)
        ``coefs[l]`` minimises eq. (7.1) at ``lambdas[l]``.
    objective : ndarray, shape (L,)
        F at the solution.
    loglik : ndarray, shape (L,)
    kkt_max_violation : ndarray, shape (L,)
        ``max_j kappa_j`` (eq. 7.3) over **all** p coordinates at the returned solution.
    n_strong_violations : ndarray of int, shape (L,)
        Coordinates discarded by the strong rule that violated KKT and were added back.
    n_strong_set : ndarray of int, shape (L,)
        Size of the initial candidate set.
    n_cycles : ndarray of int, shape (L,)
        Coordinate-descent sweeps.
    converged : ndarray of bool, shape (L,)
        Whether the inner stopping rule was met within ``max_cycles`` sweeps.
    traces : dict
        ``{l: list of F after every accepted coordinate update}`` when requested.
    """

    lambdas: NDArray[np.float64]
    coefs: NDArray[np.float64]
    objective: NDArray[np.float64]
    loglik: NDArray[np.float64]
    kkt_max_violation: NDArray[np.float64]
    n_strong_violations: NDArray[np.intp]
    n_strong_set: NDArray[np.intp]
    n_cycles: NDArray[np.intp]
    converged: NDArray[np.bool_]
    l1_ratio: float
    ties: str
    traces: dict[int, list[float]] = field(default_factory=dict)

    @property
    def n_nonzero(self) -> NDArray[np.intp]:
        return (self.coefs != 0).sum(axis=1)


def lambda_max(
    X: ArrayLike, time: ArrayLike, event: ArrayLike, l1_ratio: float = 1.0, ties: Ties = "breslow"
) -> float:
    """Smallest ``lam`` at which ``beta = 0`` solves eq. (7.1): eq. (7.4)."""
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    if not 0.0 < l1_ratio <= 1.0:
        raise ValueError("l1_ratio must be in (0, 1]")
    rs = build_risk_sets(time_arr, event_arr, ties)
    state = CoxState.from_eta(np.zeros(X_arr.shape[0]), rs)
    return float(np.max(np.abs(scaled_score(state, X_arr)))) / l1_ratio


def elastic_net_path(
    X: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    *,
    l1_ratio: float = 0.5,
    lambdas: ArrayLike | None = None,
    n_lambdas: int = 100,
    lambda_min_ratio: float | None = None,
    ties: Ties = "breslow",
    tol: float = 1e-8,
    kkt_tol: float | None = None,
    max_cycles: int = 2_000,
    screening: bool = True,
    trace_at: ArrayLike = (),
    armijo: float = 1e-4,
) -> PathResult:
    """Compute the elastic-net regularisation path with warm starts and strong rules.

    Parameters
    ----------
    X : array_like, shape (n, p)
        Covariates (not standardised here: standardise beforehand if the penalty
        should treat covariates on a common scale).
    time : array_like, shape (n,), strictly positive
    event : array_like of bool, shape (n,); ``False`` = right-censored
    l1_ratio : float in (0, 1]
        ``alpha`` of eq. (7.1); 1 is the lasso.
    lambdas : array_like, optional
        Strictly decreasing penalty values. If omitted, ``n_lambdas`` values
        log-spaced from ``lambda_max`` (eq. 7.4) down to ``lambda_min_ratio * lambda_max``.
    lambda_min_ratio : float, optional
        Default ``1e-4`` if ``n > p`` else ``1e-2`` (as glmnet / scikit-survival).
    ties : {"breslow", "efron"}
    tol : float
        Inner stopping rule: a sweep in which no coordinate moved by more than
        ``tol`` in the units ``h_j * |change|`` (a change of the scaled score).
    kkt_tol : float, optional
        Tolerance for declaring a screened-out coordinate a strong-rule violator;
        default ``10 * tol``.
    max_cycles : int
        Maximum coordinate sweeps per ``lam`` (a ``ConvergenceWarning`` is issued and
        ``PathResult.converged`` is False where it is reached).
    screening : bool
        Use the sequential strong rule (eq. 8.1). If False, every coordinate is a
        candidate at every ``lam`` (useful for testing the rule).
    trace_at : sequence of int
        Path indices at which to record F after every coordinate update.

    Returns
    -------
    PathResult
    """
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    if not 0.0 < l1_ratio <= 1.0:
        raise ValueError("l1_ratio must be in (0, 1]")
    n, p = X_arr.shape
    rs = build_risk_sets(time_arr, event_arr, ties)
    kkt_tol = 10.0 * tol if kkt_tol is None else kkt_tol

    zero_state = CoxState.from_eta(np.zeros(n), rs)
    score = scaled_score(zero_state, X_arr)
    lam_max = float(np.max(np.abs(score))) / l1_ratio  # eq. (7.4)
    if lambdas is None:
        if lambda_min_ratio is None:
            lambda_min_ratio = 1e-4 if n > p else 1e-2
        lambdas_arr = lam_max * np.logspace(0.0, np.log10(lambda_min_ratio), n_lambdas)
    else:
        lambdas_arr = np.asarray(lambdas, dtype=float)
        if lambdas_arr.ndim != 1 or np.any(lambdas_arr <= 0) or np.any(np.diff(lambdas_arr) >= 0):
            raise ValueError("lambdas must be positive and strictly decreasing")
    trace_set = {int(i) for i in np.atleast_1d(np.asarray(trace_at, dtype=int))}

    L = lambdas_arr.shape[0]
    coefs = np.zeros((L, p))
    objective = np.zeros(L)
    loglik = np.zeros(L)
    kkt_max = np.zeros(L)
    n_viol = np.zeros(L, dtype=np.intp)
    n_strong = np.zeros(L, dtype=np.intp)
    n_cycles = np.zeros(L, dtype=np.intp)
    converged = np.zeros(L, dtype=bool)
    traces: dict[int, list[float]] = {}

    beta = np.zeros(p)
    state = zero_state
    previous_lam = max(lam_max, float(lambdas_arr[0]))
    for index, lam in enumerate(lambdas_arr):
        prob = _Problem(X_arr, rs, float(lam), l1_ratio)
        cd = _CDState(beta=beta.copy(), state=state, value=prob.objective(state, beta))
        if index in trace_set:
            cd.trace = [cd.value]
        if screening:
            # Sequential strong rule, eq. (8.1), plus the coordinates already non-zero.
            keep = (np.abs(score) >= l1_ratio * (2.0 * lam - previous_lam)) | (cd.beta != 0)
            candidates = np.flatnonzero(keep)
        else:
            candidates = np.arange(p)
        n_strong[index] = candidates.size
        cycles = 0
        while True:
            used, ok = _solve(prob, cd, candidates, tol, max_cycles - cycles, armijo)
            cycles += used
            converged[index] = ok
            score = scaled_score(cd.state, X_arr)
            outside = np.setdiff1d(np.arange(p), candidates, assume_unique=True)
            violators = outside[np.abs(score[outside]) > prob.l1 + kkt_tol]
            if violators.size == 0 or not ok:
                break
            n_viol[index] += violators.size
            candidates = np.union1d(candidates, violators)

        beta, state = cd.beta, cd.state
        coefs[index] = beta
        objective[index] = cd.value
        loglik[index] = state.loglik
        kkt_max[index] = float(np.max(kkt_violations(beta, score, lam, l1_ratio), initial=0.0))
        n_cycles[index] = cycles
        if cd.trace is not None:
            traces[index] = cd.trace
        previous_lam = float(lam)

    if not converged.all():
        warnings.warn(
            f"coordinate descent reached max_cycles={max_cycles} at "
            f"{int((~converged).sum())} of {L} lambda values; see PathResult.converged.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return PathResult(
        lambdas=lambdas_arr,
        coefs=coefs,
        objective=objective,
        loglik=loglik,
        kkt_max_violation=kkt_max,
        n_strong_violations=n_viol,
        n_strong_set=n_strong,
        n_cycles=n_cycles,
        converged=converged,
        l1_ratio=l1_ratio,
        ties=ties,
        traces=traces,
    )


def fit_elastic_net(
    X: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    lam: float,
    *,
    l1_ratio: float = 0.5,
    ties: Ties = "breslow",
    beta0: ArrayLike | None = None,
    tol: float = 1e-8,
    max_cycles: int = 2_000,
) -> NDArray[np.float64]:
    """Solve eq. (7.1) at a single ``lam`` by coordinate descent over all coordinates.

    Prefer :func:`elastic_net_path` for several values: warm starts make the path
    cheaper than independent fits. Returns the coefficients, shape (p,).
    """
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    if lam <= 0 or not 0.0 < l1_ratio <= 1.0:
        raise ValueError("need lam > 0 and l1_ratio in (0, 1]")
    p = X_arr.shape[1]
    rs = build_risk_sets(time_arr, event_arr, ties)
    beta = np.zeros(p) if beta0 is None else check_coefficients(beta0, p).copy()
    state = CoxState.from_eta(X_arr @ beta, rs)
    prob = _Problem(X_arr, rs, float(lam), l1_ratio)
    cd = _CDState(beta=beta, state=state, value=prob.objective(state, beta))
    _, ok = _solve(prob, cd, np.arange(p), tol, max_cycles, armijo=1e-4)
    if not ok:
        warnings.warn(
            f"coordinate descent reached max_cycles={max_cycles}", ConvergenceWarning, stacklevel=2
        )
    return cd.beta
