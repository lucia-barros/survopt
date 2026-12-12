"""Seeded generator of survival data from a Cox model with known coefficients.

Model (docs/math.md eq. 2.1): ``h(t | x) = h0(t) exp(x' beta)`` with a Weibull
baseline cumulative hazard ``H0(t) = (t / scale) ** shape``; ``shape = 1`` is the
exponential baseline. Event times are drawn by inversion: since
``S(t | x) = exp(-H0(t) exp(eta))`` and ``-log U ~ Exp(1)`` for ``U ~ Uniform(0, 1)``,

    T = scale * (-log(U) * exp(-eta)) ** (1 / shape).

Censoring times are independent of ``(T, x)`` and exponential with a rate chosen so
that the expected censoring fraction equals ``censoring_rate`` (see
:func:`_censoring_rate_for`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from survopt._validation import check_survival_data


@dataclass(frozen=True)
class SyntheticData:
    """Output of :func:`simulate_cox`.

    Attributes
    ----------
    X : ndarray, shape (n, p)
        Covariates, rows i.i.d. ``N(0, Sigma)`` with ``Sigma[j, k] = rho ** |j - k|``.
    time : ndarray, shape (n,)
        Observed times ``min(T, C)`` (after optional rounding up to ``time_resolution``).
    event : ndarray of bool, shape (n,)
        ``T <= C``.
    beta : ndarray, shape (p,)
        The true coefficients.
    event_time, censoring_time : ndarray, shape (n,)
        The latent times, kept for diagnostics.
    censoring_hazard : float
        Rate of the exponential censoring distribution (``inf`` = no censoring is
        impossible; ``0.0`` means no censoring).
    """

    X: NDArray[np.float64]
    time: NDArray[np.float64]
    event: NDArray[np.bool_]
    beta: NDArray[np.float64]
    event_time: NDArray[np.float64]
    censoring_time: NDArray[np.float64]
    censoring_hazard: float


def _censoring_rate_for(event_time: NDArray[np.float64], target: float) -> float:
    """Exponential censoring rate ``mu`` whose expected censoring fraction is ``target``.

    For ``C ~ Exp(mu)`` independent of ``T``, ``P(C < T | T) = 1 - exp(-mu T)``.
    Conditionally on the drawn event times, the expected censoring fraction is
    ``mean(1 - exp(-mu T_i))``, which increases continuously from 0 (``mu = 0``) to 1
    (``mu -> inf``); its root in ``mu`` is found by Brent's method.
    """

    def excess(log_mu: float) -> float:
        return float(np.mean(-np.expm1(-np.exp(log_mu) * event_time)) - target)

    # Bracket in log(mu) around the scale of the event times.
    centre = -np.log(np.median(event_time))
    lo, hi = centre - 30.0, centre + 30.0
    return float(np.exp(brentq(excess, lo, hi, xtol=1e-12)))


def simulate_cox(
    n_samples: int,
    beta: ArrayLike,
    *,
    rng: np.random.Generator,
    shape: float = 1.0,
    scale: float = 1.0,
    censoring_rate: float = 0.3,
    rho: float = 0.0,
    time_resolution: float | None = None,
) -> SyntheticData:
    """Simulate right-censored data from a Cox model with known coefficients.

    Parameters
    ----------
    n_samples : int
        Number of observations ``n >= 1``.
    beta : array_like, shape (p,)
        True coefficients.
    rng : numpy.random.Generator
        Source of randomness (required, for reproducibility).
    shape, scale : float
        Weibull baseline ``H0(t) = (t / scale) ** shape``; ``shape = 1`` is exponential.
    censoring_rate : float in [0, 1)
        Target expected fraction of censored observations.
    rho : float in (-1, 1)
        AR(1) correlation between covariates ``j`` and ``k``: ``rho ** |j - k|``.
    time_resolution : float or None
        If given, observed times are rounded *up* to a multiple of it, which creates
        tied times (as with follow-up recorded in days) and keeps times positive.

    Returns
    -------
    SyntheticData
    """
    beta_arr = np.asarray(beta, dtype=float)
    if beta_arr.ndim != 1:
        raise ValueError("beta must be one-dimensional")
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if not 0.0 <= censoring_rate < 1.0:
        raise ValueError("censoring_rate must be in [0, 1)")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must be in (-1, 1)")
    if shape <= 0 or scale <= 0:
        raise ValueError("shape and scale must be positive")
    if time_resolution is not None and time_resolution <= 0:
        raise ValueError("time_resolution must be positive")

    p = beta_arr.shape[0]
    index = np.arange(p)
    covariance = rho ** np.abs(index[:, None] - index[None, :])
    X = rng.multivariate_normal(np.zeros(p), covariance, size=n_samples, method="cholesky")
    eta = X @ beta_arr

    # Inversion of S(t | x) = exp(-(t/scale)^shape * exp(eta)).
    exponential_draws = rng.standard_exponential(n_samples)
    event_time = scale * (exponential_draws * np.exp(-eta)) ** (1.0 / shape)

    if censoring_rate == 0.0:
        mu = 0.0
        censoring_time = np.full(n_samples, np.inf)
    else:
        mu = _censoring_rate_for(event_time, censoring_rate)
        censoring_time = rng.standard_exponential(n_samples) / mu

    time = np.minimum(event_time, censoring_time)
    event = event_time <= censoring_time
    if time_resolution is not None:
        time = np.ceil(time / time_resolution) * time_resolution

    X, time, event = check_survival_data(X, time, event)
    return SyntheticData(
        X=X,
        time=time,
        event=event,
        beta=beta_arr,
        event_time=event_time,
        censoring_time=censoring_time,
        censoring_hazard=mu,
    )
