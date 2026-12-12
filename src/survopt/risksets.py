"""Risk-set structure of right-censored data, built once in O(n log n).

See docs/math.md §5. After one stable sort by time, the risk set of every distinct
event time is a *suffix* of the sorted order, so every risk-set sum is a reverse
cumulative sum read at the first sorted position of that time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_time_event

Ties = Literal["breslow", "efron"]
TIE_METHODS: tuple[str, ...] = ("breslow", "efron")


@dataclass(frozen=True)
class RiskSets:
    """Precomputed index structure for the risk sets (math.md §1, §5).

    All arrays are read-only views of the data; nothing depends on ``beta``.

    Attributes
    ----------
    n_samples : int
    ties : {"breslow", "efron"}
    order : ndarray of int, shape (n,)
        Stable permutation sorting ``time`` increasingly.
    event : ndarray of bool, shape (n,)
        Event indicator in the *original* order.
    event_times : ndarray, shape (K,)
        Distinct event times ``tau_1 < ... < tau_K``.
    n_events : ndarray of int, shape (K,)
        ``d_k``, the number of events tied at ``tau_k``.
    start : ndarray of int, shape (K,)
        First sorted position whose time equals ``tau_k``; ``R_k = order[start[k]:]``.
    n_event_times_upto : ndarray of int, shape (n,)
        For each observation (original order), ``#{k : tau_k <= y_i}``.
    group_of : ndarray of int, shape (n,)
        ``k(i)`` for events, ``-1`` for censored observations (original order).
    event_positions : ndarray of int, shape (E,)
        Sorted positions of the ``E`` events; consecutive entries share a group.
    event_group_starts : ndarray of int, shape (K,)
        Offsets into ``event_positions`` where each group ``D_k`` begins.
    pair_group, pair_c : ndarray, shape (E,)
        One entry per ``(k, r)``, ``r = 0..d_k-1``: the group ``k`` and the Efron
        fraction ``c_kr`` of eq. (2.7) (all zeros for Breslow).
    """

    n_samples: int
    ties: str
    order: NDArray[np.intp]
    event: NDArray[np.bool_]
    event_times: NDArray[np.float64]
    n_events: NDArray[np.intp]
    start: NDArray[np.intp]
    n_event_times_upto: NDArray[np.intp]
    group_of: NDArray[np.intp]
    event_positions: NDArray[np.intp]
    event_group_starts: NDArray[np.intp]
    pair_group: NDArray[np.intp]
    pair_c: NDArray[np.float64]

    @property
    def n_event_times(self) -> int:
        """``K``, the number of distinct event times."""
        return int(self.event_times.shape[0])

    @property
    def n_total_events(self) -> int:
        """``E = sum_k d_k``."""
        return int(self.pair_group.shape[0])


def build_risk_sets(time: ArrayLike, event: ArrayLike, ties: Ties = "breslow") -> RiskSets:
    """Sort the data once and record where every risk set starts.

    Parameters
    ----------
    time : array_like, shape (n,)
        Observed times, strictly positive. Ties are allowed.
    event : array_like of bool, shape (n,)
        ``True`` = event, ``False`` = right-censored. An observation censored at
        ``tau_k`` is in ``R_k`` (censoring after events at the same time).
    ties : {"breslow", "efron"}
        Approximation for tied event times (math.md §2.3-2.4).

    Returns
    -------
    RiskSets

    Complexity: O(n log n) time (one stable sort), O(n) memory.
    """
    if ties not in TIE_METHODS:
        raise ValueError(f"ties must be one of {TIE_METHODS}, got {ties!r}")
    time_arr, event_arr = check_time_event(time, event)
    n = time_arr.shape[0]

    order = np.argsort(time_arr, kind="stable")
    time_sorted = time_arr[order]
    event_sorted = event_arr[order]

    # Distinct event times and the first sorted position of each (invariant of §5:
    # everything from that position on has time >= tau_k, everything before < tau_k).
    event_times, n_events = np.unique(time_sorted[event_sorted], return_counts=True)
    start = np.searchsorted(time_sorted, event_times, side="left")
    n_event_times_upto = np.searchsorted(event_times, time_arr, side="right")

    group_of = np.full(n, -1, dtype=np.intp)
    group_of[event_arr] = np.searchsorted(event_times, time_arr[event_arr], side="left")

    event_positions = np.flatnonzero(event_sorted)
    event_group_starts = np.concatenate(([0], np.cumsum(n_events)[:-1])).astype(np.intp)
    if event_times.size == 0:
        event_group_starts = np.zeros(0, dtype=np.intp)

    # Expand each group k into its d_k Efron "pairs" (k, r), r = 0..d_k-1.
    pair_group = np.repeat(np.arange(event_times.shape[0]), n_events)
    rank_in_group = np.arange(pair_group.shape[0]) - np.repeat(event_group_starts, n_events)
    if ties == "efron":
        pair_c = rank_in_group / np.repeat(n_events, n_events)  # c_kr = r / d_k, eq. (2.5)
    else:
        pair_c = np.zeros(pair_group.shape[0])

    return RiskSets(
        n_samples=n,
        ties=ties,
        order=order,
        event=event_arr,
        event_times=event_times,
        n_events=n_events.astype(np.intp),
        start=start.astype(np.intp),
        n_event_times_upto=n_event_times_upto.astype(np.intp),
        group_of=group_of,
        event_positions=event_positions.astype(np.intp),
        event_group_starts=event_group_starts,
        pair_group=pair_group.astype(np.intp),
        pair_c=pair_c.astype(np.float64),
    )


def reverse_cumsum(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """``out[q] = sum(values[q:])`` along axis 0."""
    return np.cumsum(values[::-1], axis=0)[::-1]


def risk_set_sums(values: NDArray[np.float64], rs: RiskSets) -> NDArray[np.float64]:
    """Sum ``values`` (original order, shape (n,) or (n, p)) over every risk set.

    Returns ``out[k] = sum_{j in R_k} values[j]``, shape (K,) or (K, p): eq. (1.1).
    O(n) (or O(np)) per call.
    """
    if rs.n_event_times == 0:
        return np.zeros((0, *values.shape[1:]))
    return reverse_cumsum(values[rs.order])[rs.start]


def event_group_sums(values: NDArray[np.float64], rs: RiskSets) -> NDArray[np.float64]:
    """Sum ``values`` (original order) over every tied-event group D_k: eq. (1.2)."""
    if rs.n_event_times == 0:
        return np.zeros((0, *values.shape[1:]))
    in_events = values[rs.order][rs.event_positions]
    return np.add.reduceat(in_events, rs.event_group_starts, axis=0)
