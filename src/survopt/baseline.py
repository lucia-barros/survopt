"""Breslow estimator of the baseline cumulative hazard and individual survival curves.

docs/math.md §9: given fitted coefficients, the cumulative baseline hazard (at
covariate vector x = 0) is the step function

    Lambda0(t) = sum_{k : tau_k <= t} d_k / S0_k(beta_hat),          eq. (9.1)

and the survival curve of a subject with linear predictor eta is
``S(t | x) = exp(-Lambda0(t) * exp(eta))``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_time_event
from survopt.risksets import build_risk_sets, risk_set_sums


@dataclass(frozen=True)
class BaselineHazard:
    """Right-continuous step function ``Lambda0`` (cumulative hazard at ``eta = 0``).

    To stay finite for any range of linear predictors the jumps are stored for a
    reference subject with ``eta = reference_eta`` (the largest training ``eta``):
    ``Lambda0(t) = reference_hazard(t) * exp(-reference_eta)``, and a subject with
    linear predictor ``eta`` has cumulative hazard
    ``reference_hazard(t) * exp(eta - reference_eta)``.

    Attributes
    ----------
    event_times : ndarray, shape (K,)
        Jump points ``tau_1 < ... < tau_K``.
    reference_hazard : ndarray, shape (K,)
        Cumulative hazard of the reference subject at each ``tau_k``.
    reference_eta : float
    """

    event_times: NDArray[np.float64]
    reference_hazard: NDArray[np.float64]
    reference_eta: float = 0.0

    @property
    def cumulative_hazard(self) -> NDArray[np.float64]:
        """``Lambda0(tau_k)``, shape (K,) (may underflow if ``reference_eta`` is huge)."""
        return self.reference_hazard * np.exp(-self.reference_eta)

    def _reference(self, times: ArrayLike) -> NDArray[np.float64]:
        times_arr = np.asarray(times, dtype=float)
        index = np.searchsorted(self.event_times, times_arr, side="right") - 1
        padded = np.concatenate(([0.0], self.reference_hazard))
        return padded[index + 1]

    def __call__(self, times: ArrayLike) -> NDArray[np.float64]:
        """Evaluate ``Lambda0`` at ``times`` (0 before the first event time)."""
        return self._reference(times) * np.exp(-self.reference_eta)

    def cumulative_hazard_matrix(self, eta: ArrayLike, times: ArrayLike) -> NDArray[np.float64]:
        """``Lambda0(t) * exp(eta)`` for every subject and time, shape (m, T)."""
        eta_arr = np.asarray(eta, dtype=float)
        with np.errstate(divide="ignore"):
            log_hazard = np.log(self._reference(times))
        return np.exp((eta_arr - self.reference_eta)[:, None] + log_hazard[None, :])

    def survival(self, eta: ArrayLike, times: ArrayLike) -> NDArray[np.float64]:
        """Survival probabilities ``S(t | x) = exp(-Lambda0(t) exp(eta))``.

        Parameters
        ----------
        eta : array_like, shape (m,)
            Linear predictors ``x' beta_hat`` (same covariate coding as in training).
        times : array_like, shape (T,)

        Returns
        -------
        ndarray, shape (m, T)
        """
        return np.exp(-self.cumulative_hazard_matrix(eta, times))


def breslow_estimator(eta: ArrayLike, time: ArrayLike, event: ArrayLike) -> BaselineHazard:
    """Breslow estimator of the cumulative baseline hazard, eq. (9.1).

    Parameters
    ----------
    eta : array_like, shape (n,)
        Fitted linear predictors ``x_i' beta_hat`` of the training subjects. The
        estimate is the cumulative hazard at ``eta = 0``.
    time : array_like, shape (n,)
        Observed times, strictly positive.
    event : array_like of bool, shape (n,)
        ``True`` = event, ``False`` = right-censored.

    Returns
    -------
    BaselineHazard

    The same estimator is used whichever tie method fitted ``beta_hat``, as in
    lifelines and scikit-survival. O(n log n).
    """
    time_arr, event_arr = check_time_event(time, event)
    eta_arr = np.asarray(eta, dtype=float)
    if eta_arr.shape != time_arr.shape or not np.all(np.isfinite(eta_arr)):
        raise ValueError("eta must be finite with the same shape as time")
    rs = build_risk_sets(time_arr, event_arr, "breslow")
    # With weights exp(eta - shift) the jumps d_k / S0_k are those of a subject with
    # eta = shift (eq. 4.7); keeping that reference avoids overflow and underflow.
    shift = float(eta_arr.max())
    S0_shifted = risk_set_sums(np.exp(eta_arr - shift), rs)
    return BaselineHazard(
        event_times=rs.event_times,
        reference_hazard=np.cumsum(rs.n_events / S0_shifted),
        reference_eta=shift,
    )
