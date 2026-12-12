"""Model selection and resampling utilities for the experiments (docs/math.md §12).

* :func:`stratified_folds` — K folds stratified by the event indicator.
* :func:`cv_log_likelihood_path` / :class:`ElasticNetCV` — choose the elastic-net
  penalty by the cross-validated partial log-likelihood of Verweij & van
  Houwelingen (1993), using only the data passed in (the outer training fold).
* :func:`bootstrap_samples` / :func:`bootstrap_percentile_interval` — percentile
  bootstrap of a statistic of test-set subjects.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_survival_data
from survopt.baseline import breslow_estimator
from survopt.elasticnet import elastic_net_path, lambda_max
from survopt.likelihood import CoxState
from survopt.model import _SurvivalPredictor, standardisation
from survopt.risksets import Ties, build_risk_sets


def stratified_folds(
    event: ArrayLike, n_splits: int, rng: np.random.Generator
) -> list[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Train/test index pairs of a shuffled K-fold split stratified by ``event``.

    Each fold has (almost) the same proportion of events as the whole sample.
    """
    from sklearn.model_selection import StratifiedKFold

    event_arr = np.asarray(event)
    if event_arr.dtype != np.bool_:
        raise ValueError("event must be boolean")
    splitter = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=int(rng.integers(2**31))
    )
    return list(splitter.split(np.zeros(event_arr.shape[0]), event_arr))


def cv_log_likelihood_path(
    Z: NDArray[np.float64],
    time: NDArray[np.float64],
    event: NDArray[np.bool_],
    lambdas: NDArray[np.float64],
    l1_ratio: float,
    ties: Ties,
    n_splits: int,
    rng: np.random.Generator,
    tol: float = 1e-7,
) -> NDArray[np.float64]:
    """Cross-validated partial log-likelihood (eq. 12.1) for every ``lambda``.

    ``cvl(lambda) = sum_k [ l(beta_{-k}) - l_{-k}(beta_{-k}) ]``, where ``beta_{-k}`` is
    fitted without fold k, ``l`` is the log partial likelihood of all the data passed
    in and ``l_{-k}`` that of the data without fold k. Each term is the information
    that fold k adds, so the risk sets stay as large as possible (unlike evaluating
    the partial likelihood on a small fold alone). Larger is better.

    Returns an array of shape (L,).
    """
    rs_full = build_risk_sets(time, event, ties)
    total = np.zeros(lambdas.shape[0])
    for train, _ in stratified_folds(event, n_splits, rng):
        path = elastic_net_path(
            Z[train],
            time[train],
            event[train],
            l1_ratio=l1_ratio,
            lambdas=lambdas,
            ties=ties,
            tol=tol,
        )
        rs_train = build_risk_sets(time[train], event[train], ties)
        for index, beta in enumerate(path.coefs):
            full = CoxState.from_eta(Z @ beta, rs_full).loglik
            without = CoxState.from_eta(Z[train] @ beta, rs_train).loglik
            total[index] += full - without
    return total


@dataclass
class ElasticNetCV(_SurvivalPredictor):
    """Elastic-net Cox model whose penalty is chosen by inner cross-validation.

    ``fit`` standardises the data it receives, builds a log-spaced grid of
    ``n_lambdas`` values from ``lambda_max`` down to ``lambda_min_ratio * lambda_max``,
    picks the ``lambda`` maximising :func:`cv_log_likelihood_path` over ``n_splits``
    inner folds, and refits on all the data it received. Nothing outside that data is
    used, so inside an outer cross-validation the choice uses training folds only.
    """

    l1_ratio: float = 0.5
    ties: Ties = "breslow"
    n_lambdas: int = 25
    lambda_min_ratio: float = 0.01
    n_splits: int = 3
    seed: int = 0

    def fit(self, X: ArrayLike, time: ArrayLike, event: ArrayLike) -> ElasticNetCV:
        X_arr, time_arr, event_arr = check_survival_data(X, time, event)
        mean, scale = standardisation(X_arr)
        Z = (X_arr - mean) / scale
        lam_max = lambda_max(Z, time_arr, event_arr, self.l1_ratio, self.ties)
        lambdas = lam_max * np.logspace(0.0, np.log10(self.lambda_min_ratio), self.n_lambdas)
        rng = np.random.default_rng(self.seed)
        cvl = cv_log_likelihood_path(
            Z, time_arr, event_arr, lambdas, self.l1_ratio, self.ties, self.n_splits, rng
        )
        best = int(np.argmax(cvl))
        path = elastic_net_path(
            Z,
            time_arr,
            event_arr,
            l1_ratio=self.l1_ratio,
            lambdas=lambdas[: best + 1],
            ties=self.ties,
        )
        self.lambdas_, self.cv_loglik_, self.lambda_ = lambdas, cvl, float(lambdas[best])
        self.path_ = path
        self.coef_ = path.coefs[-1] / scale
        self.baseline_ = breslow_estimator(X_arr @ self.coef_, time_arr, event_arr)
        return self


def bootstrap_samples(
    statistic: Callable[[NDArray[np.intp]], ArrayLike],
    n: int,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> tuple[NDArray[np.float64], int]:
    """Evaluate ``statistic`` on ``n_boot`` resamples of ``n`` subjects with replacement.

    ``statistic`` receives an index array of length ``n`` and returns a number or an
    array of fixed shape ``s`` (e.g. several models' metrics on the same resample, so
    that differences between them are paired). Resamples on which it raises
    ``ValueError`` (e.g. no comparable pairs) are skipped and counted.

    Returns ``(values, n_failed)`` with ``values`` of shape ``(n_boot - n_failed, *s)``.
    """
    values, failed = [], 0
    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        try:
            values.append(np.asarray(statistic(index), dtype=float))
        except ValueError:
            failed += 1
    if not values:
        raise ValueError("the statistic failed on every bootstrap resample")
    return np.stack(values), failed


def bootstrap_percentile_interval(
    statistic: Callable[[NDArray[np.intp]], ArrayLike],
    n: int,
    rng: np.random.Generator,
    n_boot: int = 1000,
    level: float = 0.95,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Percentile bootstrap interval of ``statistic`` (see :func:`bootstrap_samples`).

    Returns ``(lower, upper, n_failed)`` with ``lower`` and ``upper`` of shape ``s``.
    """
    values, failed = bootstrap_samples(statistic, n, rng, n_boot)
    alpha = (1.0 - level) / 2.0
    lower, upper = np.quantile(values, [alpha, 1.0 - alpha], axis=0)
    return lower, upper, failed
