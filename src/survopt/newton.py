"""Damped Newton–Raphson for the unpenalised and ridge-penalised Cox model.

Minimises ``f(beta) = -l(beta) + (penalty / 2) * ||beta||^2`` (docs/math.md eq. 6.1)
with Newton directions from a Cholesky solve, Armijo backtracking (eq. 6.3), and the
Newton decrement (eq. 6.2) as stopping criterion. Separation (math.md §3.4, §6.5) is
flagged when the fitted linear predictor spreads over more than ``max_eta_range``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import linprog

from survopt._validation import check_coefficients, check_survival_data
from survopt.likelihood import CoxState
from survopt.risksets import RiskSets, Ties, build_risk_sets


class ConvergenceWarning(UserWarning):
    """The optimiser stopped without meeting its convergence criterion."""


class SingularHessianError(np.linalg.LinAlgError):
    """The Hessian of the objective is not positive definite (e.g. a constant column)."""


@dataclass(frozen=True)
class IterationRecord:
    """Diagnostics of one Newton iteration, evaluated at the iterate *before* the step."""

    iteration: int
    objective: float
    newton_decrement_sq: float
    gradient_inf_norm: float
    step_size: float
    eta_range: float


@dataclass(frozen=True)
class NewtonResult:
    """Output of :func:`fit_newton`.

    Attributes
    ----------
    coef : ndarray, shape (p,)
    loglik : float
        Unpenalised partial log-likelihood at ``coef``.
    objective : float
        ``-loglik + penalty/2 ||coef||^2``.
    gradient : ndarray, shape (p,)
        Gradient of the objective at ``coef`` (zero at the optimum).
    covariance : ndarray, shape (p, p)
        Inverse of the objective's Hessian. For ``penalty = 0`` this is the
        inverse observed information; for ``penalty > 0`` it is only a curvature
        summary, not a sampling variance (math.md §6.4).
    standard_errors : ndarray, shape (p,)
    status : {"converged", "max_iter", "separation_suspected"}
    n_iter : int
    history : list of IterationRecord
    """

    coef: NDArray[np.float64]
    loglik: float
    objective: float
    gradient: NDArray[np.float64]
    covariance: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    status: str
    n_iter: int
    ties: str
    penalty: float
    history: list[IterationRecord] = field(default_factory=list)

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def _objective_terms(beta, X, rs, penalty):
    state = CoxState.from_eta(X @ beta, rs)
    value = -state.loglik + 0.5 * penalty * float(beta @ beta)
    return state, value


def _has_linear_tail(
    history: list[IterationRecord], n_ratios: int = 3, local: float = 1e-2, min_ratio: float = 1e-2
) -> bool:
    """True if the last ``n_ratios`` decrement ratios in the local phase are all large.

    Near a finite optimum with a non-singular Hessian Newton converges quadratically,
    so ``d_{t+1} / d_t`` (``d`` = squared Newton decrement) tends to 0. Under separation
    the "optimum" is at infinity, the Hessian vanishes along the separating direction,
    and the decrement only shrinks geometrically (math.md §6.5): a sustained ratio of at
    least ``min_ratio`` while ``d < local`` is the signature of that case.
    """
    d = [h.newton_decrement_sq for h in history if h.newton_decrement_sq < local]
    if len(d) < n_ratios + 1:
        return False
    tail = d[-(n_ratios + 1) :]
    return all(b >= min_ratio * a for a, b in pairwise(tail))


def fit_newton(
    X: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    *,
    ties: Ties = "efron",
    penalty: float = 0.0,
    beta0: ArrayLike | None = None,
    tol: float = 1e-10,
    gradient_tol: float = 1e-9,
    max_iter: int = 100,
    max_eta_range: float = 30.0,
    armijo: float = 1e-4,
    shrink: float = 0.5,
    risk_sets: RiskSets | None = None,
) -> NewtonResult:
    """Fit a (ridge-penalised) Cox model by damped Newton–Raphson.

    Parameters
    ----------
    X : array_like, shape (n, p)
        Covariates. Not centred or scaled here; the penalty acts on ``beta`` as given.
    time : array_like, shape (n,)
        Observed times, strictly positive.
    event : array_like of bool, shape (n,)
        ``True`` = event, ``False`` = right-censored.
    ties : {"breslow", "efron"}
    penalty : float >= 0
        Ridge parameter ``lambda`` of eq. (6.1), in log-likelihood units.
    beta0 : array_like, shape (p,), optional
        Starting point (default zeros).
    tol : float
        Stop when half the squared Newton decrement, which estimates the
        objective gap ``f(beta) - f*``, is at most ``tol`` (eq. 6.2), or at most
        ``16 * eps * (1 + |f|)``, the rounding level of the objective.
    gradient_tol : float
        Also stop when ``max |grad f| <= gradient_tol``.
    max_iter : int
    max_eta_range : float
        Stop with ``status = "separation_suspected"`` if ``max(eta) - min(eta)``
        exceeds this (a hazard ratio of ``exp(max_eta_range)`` between two subjects).
        The status is also set if the iterations met the stopping rule only after a
        linear (instead of quadratic) tail, see :func:`_has_linear_tail`.
    armijo, shrink : float
        Backtracking parameters ``sigma`` and ``rho`` of eq. (6.3).
    risk_sets : RiskSets, optional
        Precomputed structure for ``(time, event, ties)``, to avoid re-sorting.

    Returns
    -------
    NewtonResult

    Raises
    ------
    SingularHessianError
        If the Hessian of the objective is not positive definite at some iterate
        (for example a constant or duplicated column with ``penalty = 0``).

    Warns
    -----
    ConvergenceWarning
        If the status is not ``"converged"``.
    """
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    if penalty < 0:
        raise ValueError("penalty must be non-negative")
    n, p = X_arr.shape
    rs = risk_sets if risk_sets is not None else build_risk_sets(time_arr, event_arr, ties)
    if rs.n_samples != n or rs.ties != ties:
        raise ValueError("risk_sets does not match the data or the tie method")
    beta = np.zeros(p) if beta0 is None else check_coefficients(beta0, p).copy()

    state, value = _objective_terms(beta, X_arr, rs, penalty)
    history: list[IterationRecord] = []
    status = "max_iter"
    n_iter = 0
    for iteration in range(max_iter + 1):
        grad = -state.gradient(X_arr) + penalty * beta  # eq. (6.1)
        hess = -state.hessian(X_arr) + penalty * np.eye(p)
        eta_range = float(np.ptp(state.eta)) if n else 0.0
        if eta_range > max_eta_range:
            status = "separation_suspected"
            break
        try:
            factor = cho_factor(hess, lower=True, check_finite=True)
        except LinAlgError as err:
            raise SingularHessianError(
                f"Hessian not positive definite at iteration {iteration}; check for constant "
                "or collinear covariates, or use penalty > 0."
            ) from err
        direction = -cho_solve(factor, grad)
        decrement_sq = float(-grad @ direction)  # eq. (6.2)
        grad_norm = float(np.max(np.abs(grad))) if p else 0.0
        # The objective is only known to about eps * |f|; a smaller predicted decrease
        # cannot be realised, so it also counts as convergence.
        rounding_floor = 16.0 * np.finfo(float).eps * (1.0 + abs(value))
        if decrement_sq / 2.0 <= max(tol, rounding_floor) or grad_norm <= gradient_tol:
            history.append(
                IterationRecord(iteration, value, decrement_sq, grad_norm, 0.0, eta_range)
            )
            status = "converged"
            break
        if iteration == max_iter:
            history.append(
                IterationRecord(iteration, value, decrement_sq, grad_norm, 0.0, eta_range)
            )
            break

        # Armijo backtracking, eq. (6.3): grad @ direction = -decrement_sq < 0.
        step = 1.0
        while True:
            candidate = beta + step * direction
            cand_state, cand_value = _objective_terms(candidate, X_arr, rs, penalty)
            if cand_value <= value - armijo * step * decrement_sq:
                break
            step *= shrink
            if step < 1e-14:
                # No decrease is representable: we are at the limit of float64 precision.
                cand_state, cand_value, candidate, step = state, value, beta, 0.0
                break
        history.append(IterationRecord(iteration, value, decrement_sq, grad_norm, step, eta_range))
        n_iter = iteration + 1
        if step == 0.0:
            status = "converged" if decrement_sq / 2.0 <= 1e3 * tol else "max_iter"
            break
        beta, state, value = candidate, cand_state, cand_value

    if status == "converged" and _has_linear_tail(history):
        status = "separation_suspected"

    grad = -state.gradient(X_arr) + penalty * beta
    hess = -state.hessian(X_arr) + penalty * np.eye(p)
    try:
        covariance = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        covariance = np.full((p, p), np.nan)
    standard_errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    if status != "converged":
        warnings.warn(
            f"Newton-Raphson stopped with status {status!r} after {n_iter} iterations.",
            ConvergenceWarning,
            stacklevel=2,
        )
    return NewtonResult(
        coef=beta,
        loglik=state.loglik,
        objective=value,
        gradient=grad,
        covariance=covariance,
        standard_errors=standard_errors,
        status=status,
        n_iter=n_iter,
        ties=ties,
        penalty=float(penalty),
        history=history,
    )


def separation_certificate(
    X: ArrayLike, time: ArrayLike, event: ArrayLike
) -> tuple[bool, NDArray[np.float64]]:
    """Decide by linear programming whether the data are separated (math.md eq. 3.5).

    Solves ``max sum_(i,j) (x_i - x_j)' u`` over ``u in [-1, 1]^p`` subject to
    ``(x_i - x_j)' u >= 0`` for every event ``i`` and every ``j`` at risk at ``y_i``.
    The data are separated (the maximum partial likelihood estimate does not exist)
    iff the optimum is strictly positive.

    Builds all O(n^2) event/risk-set pairs: intended as a diagnostic for n up to a
    few hundred.

    Returns
    -------
    (separated, u) : bool and the maximising direction, shape (p,).
    """
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    events = np.flatnonzero(event_arr)
    rows = []
    for i in events:
        at_risk = np.flatnonzero(time_arr >= time_arr[i])
        at_risk = at_risk[at_risk != i]
        rows.append(X_arr[i] - X_arr[at_risk])
    if not rows or sum(r.shape[0] for r in rows) == 0:
        return False, np.zeros(X_arr.shape[1])
    D = np.vstack(rows)
    scale = max(float(np.abs(D).max()), 1.0)
    D = D / scale
    result = linprog(
        c=-D.sum(axis=0),
        A_ub=-D,
        b_ub=np.zeros(D.shape[0]),
        bounds=[(-1.0, 1.0)] * X_arr.shape[1],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"separation LP failed: {result.message}")
    u = result.x
    optimum = float(D.sum(axis=0) @ u)
    return optimum > 1e-9 * D.shape[0], u
