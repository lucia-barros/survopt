"""Schoenfeld residuals and the Grambsch–Therneau proportional-hazards test.

docs/math.md §11. For an event ``i`` at ``tau_k`` the (Efron) Schoenfeld residual is
``r_i = x_i - mean_r m_kr`` (eq. 11.1); residuals sum to the score, so they sum to
zero at the unpenalised estimate. Scaled residuals ``beta_hat + D Var(beta_hat) r_i``
(eq. 11.2) estimate ``beta(t_i)``; the test of eq. (11.3) checks for a trend in them
against the rank of the event time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import chi2

from survopt._validation import check_survival_data
from survopt.likelihood import CoxState
from survopt.newton import NewtonResult
from survopt.risksets import build_risk_sets


def schoenfeld_residuals(
    X: ArrayLike, time: ArrayLike, event: ArrayLike, beta: ArrayLike, ties: str = "efron"
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Schoenfeld residuals of every event, eq. (11.1).

    Parameters
    ----------
    X : array_like, shape (n, p)
    time, event : array_like, shape (n,)
    beta : array_like, shape (p,)
        Fitted coefficients.
    ties : {"breslow", "efron"}
        With Breslow all ``c_kr = 0`` and the mean is the risk-set mean.

    Returns
    -------
    events : ndarray of int, shape (E,)
        Indices of the events, ordered by time (stable).
    residuals : ndarray, shape (E, p)
    """
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    rs = build_risk_sets(time_arr, event_arr, ties)
    state = CoxState.from_eta(X_arr @ np.asarray(beta, dtype=float), rs)
    M = state.mean_matrix(X_arr)  # one row m_kr per (k, r), eq. (3.1)
    # Average of m_kr over r = 0..d_k-1 for each event time k.
    group_mean = np.add.reduceat(M, rs.event_group_starts, axis=0) / rs.n_events[:, None]
    events = rs.order[rs.event_positions]  # original indices of events, time-ordered
    residuals = X_arr[events] - group_mean[rs.group_of[events]]
    return events, residuals


@dataclass(frozen=True)
class PHTest:
    """Proportional-hazards test per covariate (eq. 11.3, rank time transform)."""

    statistic: NDArray[np.float64]
    p_value: NDArray[np.float64]
    event_times: NDArray[np.float64]
    scaled_residuals: NDArray[np.float64]


def proportional_hazards_test(
    X: ArrayLike, time: ArrayLike, event: ArrayLike, fit: NewtonResult
) -> PHTest:
    """Grambsch–Therneau test with the rank time transform, as in lifelines.

    Parameters
    ----------
    X, time, event :
        The training data of ``fit``.
    fit : NewtonResult
        An unpenalised fit (its covariance is the inverse observed information).

    Returns
    -------
    PHTest with one statistic and p-value (chi-squared, 1 df) per covariate, the
    event times and the scaled residuals ``beta_hat + D Var r_i`` (shape (E, p)).
    """
    X_arr, time_arr, event_arr = check_survival_data(X, time, event)
    events, residuals = schoenfeld_residuals(X_arr, time_arr, event_arr, fit.coef, fit.ties)
    n_events = events.size
    centred_scaled = n_events * residuals @ fit.covariance  # eq. (11.2) minus beta_hat
    # Rank transform: the k-th event in time order gets g = k (lifelines' "rank").
    g = np.arange(1, n_events + 1, dtype=float)
    g -= g.mean()
    variance = np.diag(fit.covariance)
    statistic = (g @ centred_scaled) ** 2 / (n_events * variance * (g @ g))
    return PHTest(
        statistic=statistic,
        p_value=chi2.sf(statistic, df=1),
        event_times=time_arr[events],
        scaled_residuals=centred_scaled + fit.coef,
    )
