"""Input validation shared by every public function.

The rule is: reject invalid input with a clear message, never coerce silently.
The only conversion performed is the lossless widening of integer or float
covariates and times to ``float64``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class SurvivalDataError(ValueError):
    """Raised when survival data (times, events, covariates) are invalid."""


def _as_float_array(values: ArrayLike, name: str, ndim: int) -> NDArray[np.float64]:
    array = np.asarray(values)
    if array.dtype == np.bool_ or not (
        np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)
    ):
        raise SurvivalDataError(
            f"{name} must be a numeric (int or float) array, got dtype {array.dtype}."
        )
    if array.ndim != ndim:
        raise SurvivalDataError(f"{name} must be {ndim}-dimensional, got shape {array.shape}.")
    array = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(array)):
        n_bad = int(np.size(array) - np.isfinite(array).sum())
        raise SurvivalDataError(f"{name} contains {n_bad} missing or non-finite value(s).")
    return array


def check_time_event(
    time: ArrayLike, event: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Validate observed times and event indicators.

    Parameters
    ----------
    time : array_like, shape (n,)
        Observed time ``y_i = min(T_i, C_i)``; numeric, finite and strictly positive.
    event : array_like of bool, shape (n,)
        ``True`` if ``y_i`` is an event time, ``False`` if it is a right-censoring time.
        Must have boolean dtype: 0/1 integers are rejected to avoid ambiguity about
        which value means "censored".

    Returns
    -------
    time : ndarray of float64, shape (n,)
    event : ndarray of bool, shape (n,)

    Raises
    ------
    SurvivalDataError
        If shapes differ, times are missing, non-finite or not positive, or events
        are not boolean.
    """
    time_arr = _as_float_array(time, "time", ndim=1)
    event_arr = np.asarray(event)
    if event_arr.dtype != np.bool_:
        raise SurvivalDataError(
            "event must have boolean dtype (True = event, False = censored), "
            f"got {event_arr.dtype}."
        )
    if event_arr.ndim != 1:
        raise SurvivalDataError(f"event must be 1-dimensional, got shape {event_arr.shape}.")
    if time_arr.shape != event_arr.shape:
        raise SurvivalDataError(
            "time and event must have the same length, "
            f"got {time_arr.shape[0]} and {event_arr.shape[0]}."
        )
    if time_arr.shape[0] == 0:
        raise SurvivalDataError("time and event are empty.")
    if np.any(time_arr <= 0):
        raise SurvivalDataError(
            f"time must be strictly positive; found {int((time_arr <= 0).sum())} value(s) <= 0."
        )
    return time_arr, event_arr


def check_survival_data(
    X: ArrayLike, time: ArrayLike, event: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Validate a covariate matrix together with times and events.

    Parameters
    ----------
    X : array_like, shape (n, p)
        Covariates; numeric and finite. Columns are not centred or scaled here.
    time, event :
        See :func:`check_time_event`.

    Returns
    -------
    X : ndarray of float64, shape (n, p)
    time : ndarray of float64, shape (n,)
    event : ndarray of bool, shape (n,)
    """
    time_arr, event_arr = check_time_event(time, event)
    X_arr = _as_float_array(X, "X", ndim=2)
    if X_arr.shape[0] != time_arr.shape[0]:
        raise SurvivalDataError(
            f"X has {X_arr.shape[0]} rows but time has {time_arr.shape[0]} entries."
        )
    return X_arr, time_arr, event_arr


def check_coefficients(beta: ArrayLike, n_features: int) -> NDArray[np.float64]:
    """Validate a coefficient vector of length ``n_features``."""
    beta_arr = _as_float_array(beta, "beta", ndim=1)
    if beta_arr.shape[0] != n_features:
        raise SurvivalDataError(f"beta has length {beta_arr.shape[0]}, expected {n_features}.")
    return beta_arr
