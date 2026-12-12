"""Cox partial log-likelihood, gradient and Hessian for Breslow and Efron ties.

Everything here follows the per-observation form of docs/math.md §4: once the
weights ``a_i`` (eq. 4.2) are known, the gradient is ``X' (delta - w * a)`` (eq. 4.3)
and the Hessian is ``-X' diag(w * a) X + M' M`` (eq. 4.4). Weights are shifted by
``max(eta)`` before exponentiation (eq. 4.7), so no evaluation overflows.

Typical use::

    rs = build_risk_sets(time, event, ties="efron")
    state = CoxState.from_eta(X @ beta, rs)
    state.loglik, state.gradient(X), state.hessian(X)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_coefficients, check_survival_data
from survopt.risksets import RiskSets, Ties, build_risk_sets, event_group_sums, risk_set_sums


@dataclass(frozen=True)
class CoxState:
    """All ``beta``-dependent quantities that only need the linear predictor.

    Attributes
    ----------
    rs : RiskSets
    eta : ndarray, shape (n,)
        Linear predictor ``X beta`` (original order).
    w : ndarray, shape (n,)
        Shifted relative risks ``exp(eta - shift)``, all in ``(0, 1]``.
    shift : float
        ``max(eta)`` (0 if there are no observations).
    phi : ndarray, shape (E,)
        Shifted Efron denominators ``phi_kr`` for every pair (k, r), eq. (2.5).
    a : ndarray, shape (n,)
        Per-observation weights of eq. (4.2), scaled by ``exp(shift)`` so that
        ``w * a`` is invariant (eq. 4.7).
    loglik : float
        Partial log-likelihood, eq. (4.6) with the shift correction (4.7).
    """

    rs: RiskSets
    eta: NDArray[np.float64]
    w: NDArray[np.float64]
    shift: float
    phi: NDArray[np.float64]
    a: NDArray[np.float64]
    loglik: float

    @classmethod
    def from_eta(cls, eta: NDArray[np.float64], rs: RiskSets) -> CoxState:
        """Evaluate the state at linear predictor ``eta``; O(n) after the sort."""
        eta = np.asarray(eta, dtype=np.float64)
        if eta.shape != (rs.n_samples,):
            raise ValueError(f"eta must have shape ({rs.n_samples},), got {eta.shape}")
        if not np.all(np.isfinite(eta)):
            raise FloatingPointError("linear predictor contains non-finite values")
        shift = float(eta.max()) if eta.size else 0.0
        w = np.exp(eta - shift)  # eq. (4.7): every w_i in (0, 1]

        S0 = risk_set_sums(w, rs)  # eq. (1.1)
        T0 = event_group_sums(w, rs)  # eq. (1.2)
        phi = S0[rs.pair_group] - rs.pair_c * T0[rs.pair_group]  # eq. (2.5)

        K = rs.n_event_times
        A = np.bincount(rs.pair_group, weights=1.0 / phi, minlength=K)  # eq. (4.1)
        C = np.bincount(rs.pair_group, weights=rs.pair_c / phi, minlength=K)
        cumulative_A = np.concatenate(([0.0], np.cumsum(A)))
        a = cumulative_A[rs.n_event_times_upto]  # sum of A_k over tau_k <= y_i, eq. (4.2)
        events = rs.event
        a[events] -= C[rs.group_of[events]]

        # eq. (4.6) with (4.7): log phi_kr = log(shifted phi) + shift.
        loglik = float(eta[events].sum() - np.log(phi).sum() - shift * rs.n_total_events)
        return cls(rs=rs, eta=eta, w=w, shift=shift, phi=phi, a=a, loglik=loglik)

    # --- derivatives with respect to eta -------------------------------------------------

    @property
    def residual(self) -> NDArray[np.float64]:
        """``delta - w * a``: gradient of ``loglik`` w.r.t. ``eta`` at fixed ``a``.

        For Breslow ties these are the martingale residuals (math.md §4.2).
        """
        return self.rs.event.astype(np.float64) - self.w * self.a

    # --- derivatives with respect to beta ------------------------------------------------

    def gradient(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Score vector, eq. (4.3). Shape (p,); O(np)."""
        return X.T @ self.residual

    def mean_matrix(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Rows ``m_kr`` of eq. (3.1), one per pair (k, r): shape (E, p); O(np)."""
        rs = self.rs
        WX = self.w[:, None] * X
        S1 = risk_set_sums(WX, rs)
        T1 = event_group_sums(WX, rs)
        numerator = S1[rs.pair_group] - rs.pair_c[:, None] * T1[rs.pair_group]
        return numerator / self.phi[:, None]

    def hessian(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Hessian of the log-likelihood, eq. (4.4). Shape (p, p); O(np^2)."""
        M = self.mean_matrix(X)
        weighted = (self.w * self.a)[:, None] * X
        H = M.T @ M - X.T @ weighted
        return 0.5 * (H + H.T)  # remove rounding asymmetry

    def hessian_diagonal(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Diagonal of the Hessian, eq. (4.5). Shape (p,); O(np)."""
        M = self.mean_matrix(X)
        return np.einsum("ij,ij->j", M, M) - (self.w * self.a) @ (X * X)

    def coordinate_derivatives(self, x_j: NDArray[np.float64]) -> tuple[float, float]:
        """First and second derivative of ``loglik`` along one covariate column.

        Parameters
        ----------
        x_j : ndarray, shape (n,)
            Column ``j`` of ``X``.

        Returns
        -------
        (g_j, H_jj) : the ``j``-th entries of eq. (4.3) and (4.5); O(n).
        """
        rs = self.rs
        wx = self.w * x_j
        S1 = risk_set_sums(wx, rs)
        T1 = event_group_sums(wx, rs)
        m = (S1[rs.pair_group] - rs.pair_c * T1[rs.pair_group]) / self.phi
        g = float(x_j @ self.residual)
        h = float(m @ m - (self.w * self.a) @ (x_j * x_j))
        return g, h


def _state(beta: ArrayLike, X: ArrayLike, time: ArrayLike, event: ArrayLike, ties: Ties):
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    beta_arr = check_coefficients(beta, X_arr.shape[1])
    rs = build_risk_sets(time_arr, event_arr, ties)
    return X_arr, CoxState.from_eta(X_arr @ beta_arr, rs)


def log_likelihood(
    beta: ArrayLike, X: ArrayLike, time: ArrayLike, event: ArrayLike, ties: Ties = "breslow"
) -> float:
    """Cox partial log-likelihood ``l(beta)``, eq. (2.4) (Breslow) or (2.6) (Efron).

    Parameters
    ----------
    beta : array_like, shape (p,)
    X : array_like, shape (n, p)
    time : array_like, shape (n,), strictly positive
    event : array_like of bool, shape (n,); ``False`` = right-censored
    ties : {"breslow", "efron"}

    Returns
    -------
    float. Equals 0 when there are no events (empty product).

    Convenience wrapper: it re-sorts the data on every call. Optimisers build the
    :class:`RiskSets` once and use :class:`CoxState` directly.
    """
    _, state = _state(beta, X, time, event, ties)
    return state.loglik


def gradient(
    beta: ArrayLike, X: ArrayLike, time: ArrayLike, event: ArrayLike, ties: Ties = "breslow"
) -> NDArray[np.float64]:
    """Score ``nabla l(beta)``, shape (p,), eq. (3.2) = (4.3). See :func:`log_likelihood`."""
    X_arr, state = _state(beta, X, time, event, ties)
    return state.gradient(X_arr)


def hessian(
    beta: ArrayLike, X: ArrayLike, time: ArrayLike, event: ArrayLike, ties: Ties = "breslow"
) -> NDArray[np.float64]:
    """Hessian ``nabla^2 l(beta)``, shape (p, p), eq. (3.3) = (4.4). Negative semidefinite."""
    X_arr, state = _state(beta, X, time, event, ties)
    return state.hessian(X_arr)
