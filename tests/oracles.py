"""Naive reference implementations used only by the tests.

They follow docs/math.md literally, one event time at a time, with explicit loops
and no algebraic shortcuts: O(n K) for the risk sets and O(n K p^2) for the Hessian.
Speed is irrelevant; obviousness is the point.
"""

from __future__ import annotations

import numpy as np


def event_groups(time, event):
    """Distinct event times tau_k and the index sets D_k, R_k (math.md §1)."""
    taus = np.unique(time[event])
    groups = []
    for tau in taus:
        D = [i for i in range(len(time)) if time[i] == tau and event[i]]
        R = [j for j in range(len(time)) if time[j] >= tau]
        groups.append((tau, D, R))
    return groups


def risk_set_sums(time, event, w):
    """S0_k = sum of w over R_k and T0_k = sum of w over D_k, for every event time."""
    S0, T0 = [], []
    for _, D, R in event_groups(time, event):
        S0.append(sum(w[j] for j in R))
        T0.append(sum(w[j] for j in D))
    return np.array(S0), np.array(T0)


def _c_values(d, ties):
    return [0.0 if ties == "breslow" else r / d for r in range(d)]


def log_likelihood(beta, X, time, event, ties):
    """Eq. (2.4) / (2.6), with w = exp(eta) computed directly (no shift)."""
    eta = X @ beta
    w = np.exp(eta)
    total = 0.0
    for _, D, R in event_groups(time, event):
        d = len(D)
        S0 = sum(w[j] for j in R)
        T0 = sum(w[j] for j in D)
        total += sum(eta[i] for i in D)
        for c in _c_values(d, ties):
            total -= np.log(S0 - c * T0)
    return total


def gradient(beta, X, time, event, ties):
    """Eq. (3.2)."""
    w = np.exp(X @ beta)
    g = np.zeros(X.shape[1])
    for _, D, R in event_groups(time, event):
        d = len(D)
        S0 = sum(w[j] for j in R)
        S1 = sum(w[j] * X[j] for j in R)
        T0 = sum(w[j] for j in D)
        T1 = sum((w[j] * X[j] for j in D), np.zeros(X.shape[1]))
        g += sum(X[i] for i in D)
        for c in _c_values(d, ties):
            g -= (S1 - c * T1) / (S0 - c * T0)
    return g


def hessian(beta, X, time, event, ties):
    """Eq. (3.3)."""
    w = np.exp(X @ beta)
    p = X.shape[1]
    H = np.zeros((p, p))
    for _, D, R in event_groups(time, event):
        d = len(D)
        S0 = sum(w[j] for j in R)
        S1 = sum(w[j] * X[j] for j in R)
        S2 = sum(w[j] * np.outer(X[j], X[j]) for j in R)
        T0 = sum(w[j] for j in D)
        T1 = sum((w[j] * X[j] for j in D), np.zeros(p))
        T2 = sum((w[j] * np.outer(X[j], X[j]) for j in D), np.zeros((p, p)))
        for c in _c_values(d, ties):
            phi = S0 - c * T0
            m = (S1 - c * T1) / phi
            H -= (S2 - c * T2) / phi - np.outer(m, m)
    return H
