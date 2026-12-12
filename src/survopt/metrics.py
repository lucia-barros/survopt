"""Evaluation metrics for survival models (docs/math.md §10).

Conventions (identical to scikit-survival, checked by the tests):

* risk scores: larger = earlier predicted failure (for Cox, ``eta = x' beta``);
* two risk scores closer than ``tied_tol = 1e-8`` count as a tie (credit 1/2);
* a subject censored at the same time as an event is still at risk then;
* the censoring distribution ``G`` is the reverse Kaplan–Meier estimate on the
  *training* data, evaluated as a right-continuous step function.

Every function validates its inputs and documents its shapes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_time_event

TIED_TOL = 1e-8


# --- Kaplan–Meier ----------------------------------------------------------------------


@dataclass(frozen=True)
class StepSurvival:
    """Right-continuous step function ``S(t)`` with jumps at ``times``.

    ``S(t) = 1`` before ``times[0]``. Evaluating after ``times[-1]`` returns the last
    value if ``extrapolate`` is True; otherwise it raises (the estimate is undefined
    there unless it has reached zero).
    """

    times: NDArray[np.float64]
    values: NDArray[np.float64]

    def __call__(self, t: ArrayLike, extrapolate: bool = True) -> NDArray[np.float64]:
        t_arr = np.asarray(t, dtype=float)
        if not extrapolate and np.any(t_arr > self.times[-1]) and self.values[-1] > 0:
            raise ValueError(f"time beyond the last observed time {self.times[-1]}")
        index = np.searchsorted(self.times, t_arr, side="right") - 1
        padded = np.concatenate(([1.0], self.values))
        return padded[index + 1]


def _counts(time: NDArray[np.float64], event: NDArray[np.bool_]):
    """Distinct times u_l, events e_l, censorings c_l and number at risk n_l."""
    unique, inverse = np.unique(time, return_inverse=True)
    n_events = np.bincount(inverse, weights=event.astype(float), minlength=unique.size)
    n_total = np.bincount(inverse, minlength=unique.size).astype(float)
    n_at_risk = time.shape[0] - np.concatenate(([0.0], np.cumsum(n_total)[:-1]))
    return unique, n_events, n_total - n_events, n_at_risk


def kaplan_meier(time: ArrayLike, event: ArrayLike) -> StepSurvival:
    """Kaplan–Meier estimate of ``S(t) = P(T > t)``, eq. (10.1).

    Parameters
    ----------
    time : array_like, shape (n,), strictly positive
    event : array_like of bool, shape (n,)

    Returns
    -------
    StepSurvival with a value at every distinct observed time.
    """
    time_arr, event_arr = check_time_event(time, event)
    unique, d, _, at_risk = _counts(time_arr, event_arr)
    return StepSurvival(unique, np.cumprod(1.0 - d / at_risk))


def censoring_kaplan_meier(time: ArrayLike, event: ArrayLike) -> StepSurvival:
    """Reverse Kaplan–Meier estimate of ``G(t) = P(C > t)``, eq. (10.2).

    At a time with both events and censorings the events are taken to happen first,
    so the censored subjects at risk are ``n_l - e_l``. If every subject had an event
    ``G = 1`` everywhere.
    """
    time_arr, event_arr = check_time_event(time, event)
    unique, d, c, at_risk = _counts(time_arr, event_arr)
    denominator = at_risk - d
    ratio = np.divide(c, denominator, out=np.zeros_like(c), where=c != 0)
    return StepSurvival(unique, np.cumprod(1.0 - ratio))


def _ipcw_at(G: StepSurvival, times: NDArray[np.float64]) -> NDArray[np.float64]:
    """``G(times)`` with the same domain rule as scikit-survival (no extrapolation)."""
    return G(times, extrapolate=False)


def _inverse_censoring_at_events(
    G: StepSurvival, time: NDArray[np.float64], event: NDArray[np.bool_], horizon: float
) -> NDArray[np.float64]:
    """``1 / G(y_i)`` for events with ``y_i <= horizon``, 0 for everyone else.

    Only those subjects use their own censoring weight in (10.5)–(10.6), so ``G`` is
    evaluated only there. Test subjects followed beyond the last training time, whose
    ``G(y_i)`` is undefined but never used, are therefore allowed. A zero ``G`` gives
    weight 0 (scikit-survival's convention for the Brier score).
    """
    inverse = np.zeros(time.shape[0])
    needed = event & (time <= horizon)
    G_y = _ipcw_at(G, time[needed])
    inverse[needed] = np.divide(1.0, G_y, out=np.zeros_like(G_y), where=G_y > 0)
    return inverse


# --- concordance -----------------------------------------------------------------------


@dataclass(frozen=True)
class Concordance:
    """Result of a concordance computation.

    ``cindex = (concordant + tied_risk / 2) / comparable`` with each pair weighted.
    """

    cindex: float
    concordant: int
    discordant: int
    tied_risk: int
    comparable: int


def _concordance(time, event, risk, weights, tied_tol) -> Concordance:
    numerator = denominator = 0.0
    concordant = discordant = tied = comparable = 0
    for i in np.flatnonzero(event):
        # Comparable partners of event i: later times, or same time but censored.
        partners = (time > time[i]) | ((time == time[i]) & ~event)
        r = risk[partners]
        ties = np.abs(r - risk[i]) <= tied_tol
        n_con = int(np.count_nonzero((r < risk[i]) & ~ties))
        n_tie = int(np.count_nonzero(ties))
        n_cmp = int(r.size)
        numerator += weights[i] * (n_con + 0.5 * n_tie)
        denominator += weights[i] * n_cmp
        concordant += n_con
        tied += n_tie
        discordant += n_cmp - n_con - n_tie
        comparable += n_cmp
    if comparable == 0:
        raise ValueError("no comparable pairs: the concordance index is undefined")
    return Concordance(numerator / denominator, concordant, discordant, tied, comparable)


def _check_risk(risk: ArrayLike, n: int) -> NDArray[np.float64]:
    risk_arr = np.asarray(risk, dtype=float)
    if risk_arr.shape != (n,) or not np.all(np.isfinite(risk_arr)):
        raise ValueError(f"risk must be a finite array of shape ({n},)")
    return risk_arr


def concordance_harrell(
    time: ArrayLike, event: ArrayLike, risk: ArrayLike, tied_tol: float = TIED_TOL
) -> Concordance:
    """Harrell's concordance index, eq. (10.3).

    Parameters
    ----------
    time : array_like, shape (n,)
    event : array_like of bool, shape (n,)
    risk : array_like, shape (n,)
        Risk scores (higher = earlier expected failure).
    tied_tol : float
        Risk scores within this distance count as tied (credit 1/2).

    Returns
    -------
    Concordance. Complexity O(n * number of events) time, O(n) memory.
    """
    time_arr, event_arr = check_time_event(time, event)
    risk_arr = _check_risk(risk, time_arr.shape[0])
    return _concordance(time_arr, event_arr, risk_arr, np.ones_like(time_arr), tied_tol)


def concordance_uno(
    train_time: ArrayLike,
    train_event: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    tau: float | None = None,
    tied_tol: float = TIED_TOL,
) -> Concordance:
    """Uno's IPCW concordance index truncated at ``tau``, eq. (10.4).

    Parameters
    ----------
    train_time, train_event : array_like, shape (m,)
        Training data, used only to estimate the censoring distribution ``G``.
    time, event, risk : array_like, shape (n,)
        Test data and risk scores.
    tau : float, optional
        Only events with ``time < tau`` contribute. ``G`` must be positive there.

    Returns
    -------
    Concordance (``cindex`` is IPCW-weighted; the counts are unweighted).
    """
    G = censoring_kaplan_meier(train_time, train_event)
    time_arr, event_arr = check_time_event(time, event)
    risk_arr = _check_risk(risk, time_arr.shape[0])
    contributes = event_arr.copy()
    if tau is not None:
        contributes &= time_arr < tau
    weights = np.zeros(time_arr.shape[0])
    G_at = _ipcw_at(G, time_arr[contributes])
    if np.any(G_at == 0):
        raise ValueError("censoring survival is zero at an event time; choose a smaller tau")
    weights[contributes] = 1.0 / G_at**2
    return _concordance(time_arr, event_arr, risk_arr, weights, tied_tol)


# --- time-dependent AUC ----------------------------------------------------------------


def _check_eval_times(times: ArrayLike, test_time: NDArray[np.float64]) -> NDArray[np.float64]:
    times_arr = np.unique(np.atleast_1d(np.asarray(times, dtype=float)))
    if times_arr.min() < test_time.min() or times_arr.max() >= test_time.max():
        raise ValueError(
            f"evaluation times must lie in [{test_time.min()}, {test_time.max()}) "
            "(the follow-up range of the test data)"
        )
    return times_arr


def cumulative_dynamic_auc(
    train_time: ArrayLike,
    train_event: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    times: ArrayLike,
    tied_tol: float = TIED_TOL,
) -> tuple[NDArray[np.float64], float]:
    """Cumulative/dynamic time-dependent AUC, eq. (10.5), and its KM-weighted mean.

    Parameters
    ----------
    train_time, train_event : training data for the censoring distribution ``G``.
    time, event : array_like, shape (n,)
        Test data.
    risk : array_like, shape (n,) or (n, T)
        Risk scores, constant or one column per evaluation time.
    times : array_like, shape (T,)
        Evaluation times in ``[min(time), max(time))``; sorted and de-duplicated.

    Returns
    -------
    auc : ndarray, shape (T,)
    mean_auc : float
        ``sum_m AUC(t_m) [S(t_{m-1}) - S(t_m)] / (1 - S(t_T))`` with the test
        Kaplan–Meier ``S`` (equals ``auc[0]`` if T = 1).

    Complexity O(T * cases * controls).
    """
    G = censoring_kaplan_meier(train_time, train_event)
    time_arr, event_arr = check_time_event(time, event)
    times_arr = _check_eval_times(times, time_arr)
    risk_arr = np.asarray(risk, dtype=float)
    if risk_arr.ndim == 1:
        risk_arr = np.repeat(_check_risk(risk_arr, time_arr.shape[0])[:, None], times_arr.size, 1)
    if risk_arr.shape != (time_arr.shape[0], times_arr.size):
        raise ValueError("risk must have shape (n,) or (n, number of times)")
    omega = _inverse_censoring_at_events(G, time_arr, event_arr, times_arr[-1])

    auc = np.empty(times_arr.size)
    for m, t in enumerate(times_arr):
        cases = np.flatnonzero((time_arr <= t) & event_arr)
        controls = time_arr > t
        r_controls = risk_arr[controls, m]
        difference = risk_arr[cases, m][:, None] - r_controls[None, :]
        ties = np.abs(difference) <= tied_tol
        credit = ((difference > 0) & ~ties).sum(axis=1) + 0.5 * ties.sum(axis=1)
        auc[m] = float(omega[cases] @ credit) / (omega[cases].sum() * r_controls.size)

    if times_arr.size == 1:
        return auc, float(auc[0])
    S = kaplan_meier(time_arr, event_arr)(times_arr)
    weights = -np.diff(np.concatenate(([1.0], S)))
    return auc, float(auc @ weights / (1.0 - S[-1]))


# --- Brier score -----------------------------------------------------------------------


def brier_score(
    train_time: ArrayLike,
    train_event: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    survival: ArrayLike,
    times: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """IPCW Brier score at each evaluation time, eq. (10.6).

    Parameters
    ----------
    train_time, train_event : training data for ``G``.
    time, event : array_like, shape (n,)
        Test data.
    survival : array_like, shape (n, T)
        Predicted ``S(t_m | x_i)``.
    times : array_like, shape (T,)
        Increasing evaluation times in ``[min(time), max(time))``.

    Returns
    -------
    (times, scores), each of shape (T,).

    A subject whose weight ``G`` is zero contributes 0 (scikit-survival's convention).
    """
    G = censoring_kaplan_meier(train_time, train_event)
    time_arr, event_arr = check_time_event(time, event)
    times_arr = _check_eval_times(times, time_arr)
    surv = np.asarray(survival, dtype=float)
    if surv.ndim == 1 and times_arr.size == 1:
        surv = surv[:, None]
    if surv.shape != (time_arr.shape[0], times_arr.size):
        raise ValueError("survival must have shape (n, number of times)")
    G_t = _ipcw_at(G, times_arr)
    inv_G_t = np.divide(1.0, G_t, out=np.zeros_like(G_t), where=G_t > 0)
    inv_G_y = _inverse_censoring_at_events(G, time_arr, event_arr, times_arr[-1])
    scores = np.empty(times_arr.size)
    for m, t in enumerate(times_arr):
        died = (time_arr <= t) & event_arr
        alive = time_arr > t
        contribution = (
            surv[:, m] ** 2 * died * inv_G_y + (1.0 - surv[:, m]) ** 2 * alive * inv_G_t[m]
        )
        scores[m] = contribution.mean()
    return times_arr, scores


def integrated_brier_contributions(
    train_time: ArrayLike,
    train_event: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    survival: ArrayLike,
    times: ArrayLike,
) -> NDArray[np.float64]:
    """Per-subject contributions (eq. 12.2) whose mean is the integrated Brier score.

    Because ``G`` comes from the training data, BS(t) in eq. (10.6) is an average of
    per-subject terms, and so is its trapezoid integral (10.7). Returns shape (n,);
    ``contributions.mean() == integrated_brier_score(...)``. Used for bootstrapping
    the IBS over test subjects with the censoring weights held fixed.
    """
    G = censoring_kaplan_meier(train_time, train_event)
    time_arr, event_arr = check_time_event(time, event)
    times_arr = _check_eval_times(times, time_arr)
    if times_arr.size < 2:
        raise ValueError("at least two evaluation times are needed")
    surv = np.asarray(survival, dtype=float)
    if surv.shape != (time_arr.shape[0], times_arr.size):
        raise ValueError("survival must have shape (n, number of times)")
    G_t = _ipcw_at(G, times_arr)
    inv_G_t = np.divide(1.0, G_t, out=np.zeros_like(G_t), where=G_t > 0)
    inv_G_y = _inverse_censoring_at_events(G, time_arr, event_arr, times_arr[-1])
    died = (time_arr[:, None] <= times_arr[None, :]) & event_arr[:, None]
    alive = time_arr[:, None] > times_arr[None, :]
    terms = surv**2 * died * inv_G_y[:, None] + (1.0 - surv) ** 2 * alive * inv_G_t[None, :]
    return np.trapezoid(terms, times_arr, axis=1) / (times_arr[-1] - times_arr[0])


def integrated_brier_score(
    train_time: ArrayLike,
    train_event: ArrayLike,
    time: ArrayLike,
    event: ArrayLike,
    survival: ArrayLike,
    times: ArrayLike,
) -> float:
    """Integrated Brier score by the trapezoid rule over ``times``, eq. (10.7)."""
    grid, scores = brier_score(train_time, train_event, time, event, survival, times)
    if grid.size < 2:
        raise ValueError("at least two evaluation times are needed")
    return float(np.trapezoid(scores, grid) / (grid[-1] - grid[0]))


# --- calibration -----------------------------------------------------------------------


@dataclass(frozen=True)
class Calibration:
    """Calibration at a fixed horizon (math.md §10.6), one entry per risk group.

    Attributes
    ----------
    horizon : float
    predicted_risk : ndarray, shape (G,)
        Mean of ``1 - S_hat(horizon | x)`` in each group.
    observed_risk : ndarray, shape (G,)
        ``1 - KM(horizon)`` within each group.
    group_size : ndarray of int, shape (G,)
    """

    horizon: float
    predicted_risk: NDArray[np.float64]
    observed_risk: NDArray[np.float64]
    group_size: NDArray[np.intp]

    @property
    def mean_absolute_error(self) -> float:
        return float(np.mean(np.abs(self.predicted_risk - self.observed_risk)))


def calibration_at_horizon(
    time: ArrayLike,
    event: ArrayLike,
    survival_at_horizon: ArrayLike,
    horizon: float,
    n_groups: int = 10,
) -> Calibration:
    """Compare predicted and Kaplan–Meier observed risk at ``horizon`` in risk groups.

    Subjects are sorted by predicted risk ``1 - S_hat(horizon | x)`` and split into
    ``n_groups`` groups of (almost) equal size with ``numpy.array_split``.
    """
    time_arr, event_arr = check_time_event(time, event)
    surv = np.asarray(survival_at_horizon, dtype=float)
    if surv.shape != time_arr.shape:
        raise ValueError("survival_at_horizon must have shape (n,)")
    if not 1 <= n_groups <= time_arr.shape[0]:
        raise ValueError("n_groups must be between 1 and n")
    order = np.argsort(1.0 - surv, kind="stable")
    predicted, observed, sizes = [], [], []
    for group in np.array_split(order, n_groups):
        predicted.append(float(np.mean(1.0 - surv[group])))
        km = kaplan_meier(time_arr[group], event_arr[group])
        observed.append(float(1.0 - km(horizon)))
        sizes.append(group.size)
    return Calibration(float(horizon), np.array(predicted), np.array(observed), np.array(sizes))
