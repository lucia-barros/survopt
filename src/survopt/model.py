"""Estimator classes that tie the optimisers to the Breslow baseline and predictions.

``CoxPH`` (Newton, unpenalised or ridge) and ``ElasticNetCox`` (coordinate descent)
share the prediction interface:

* ``predict(X)``: risk score ``eta = X beta`` (higher = earlier failure);
* ``predict_cumulative_hazard(X, times)`` and ``predict_survival(X, times)``:
  arrays of shape (m, T) from the Breslow estimator (docs/math.md §9).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from survopt._validation import check_survival_data
from survopt.baseline import BaselineHazard, breslow_estimator
from survopt.elasticnet import elastic_net_path
from survopt.newton import NewtonResult, fit_newton
from survopt.risksets import Ties


class _SurvivalPredictor:
    coef_: NDArray[np.float64]
    baseline_: BaselineHazard

    def _check_fitted(self) -> None:
        if not hasattr(self, "coef_"):
            raise RuntimeError("the model is not fitted; call fit first")

    def _check_covariates(self, X: ArrayLike) -> NDArray[np.float64]:
        self._check_fitted()
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.coef_.shape[0]:
            raise ValueError(f"X must have shape (m, {self.coef_.shape[0]})")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("X contains missing or non-finite values")
        return X_arr

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Risk scores ``X beta``, shape (m,)."""
        return self._check_covariates(X) @ self.coef_

    def predict_cumulative_hazard(self, X: ArrayLike, times: ArrayLike) -> NDArray[np.float64]:
        """``Lambda0(t) exp(x' beta)``, shape (m, T)."""
        return self.baseline_.cumulative_hazard_matrix(self.predict(X), times)

    def predict_survival(self, X: ArrayLike, times: ArrayLike) -> NDArray[np.float64]:
        """``S(t | x) = exp(-Lambda0(t) exp(x' beta))``, shape (m, T)."""
        return self.baseline_.survival(self.predict(X), times)


class CoxPH(_SurvivalPredictor):
    """Cox model fitted by Newton–Raphson, optionally with a ridge penalty.

    Parameters
    ----------
    ties : {"breslow", "efron"}
    penalty : float >= 0
        Ridge parameter on the scale of the covariates as given (eq. 6.1).
    **newton_options
        Passed to :func:`survopt.newton.fit_newton`.

    Attributes (after ``fit``)
    --------------------------
    coef_ : ndarray, shape (p,)
    result_ : NewtonResult
    baseline_ : BaselineHazard
    """

    def __init__(self, ties: Ties = "efron", penalty: float = 0.0, **newton_options) -> None:
        self.ties = ties
        self.penalty = penalty
        self.newton_options = newton_options

    def fit(self, X: ArrayLike, time: ArrayLike, event: ArrayLike) -> CoxPH:
        X_arr, time_arr, event_arr = check_survival_data(X, time, event)
        result: NewtonResult = fit_newton(
            X_arr, time_arr, event_arr, ties=self.ties, penalty=self.penalty, **self.newton_options
        )
        self.result_ = result
        self.coef_ = result.coef
        self.baseline_ = breslow_estimator(X_arr @ self.coef_, time_arr, event_arr)
        return self


class ElasticNetCox(_SurvivalPredictor):
    """Elastic-net Cox model at a single penalty, fitted along a path for warm starts.

    Covariates are standardised (mean 0, population standard deviation 1) before
    fitting, so that the penalty treats them on a common scale; coefficients are
    reported on the original scale. Constant columns get coefficient 0.

    Parameters
    ----------
    lam : float > 0
        Penalty ``lambda`` of eq. (7.1).
    l1_ratio : float in (0, 1]
    ties : {"breslow", "efron"}
    n_path : int
        Number of path points from ``lambda_max`` down to ``lam`` used as warm starts.
    """

    def __init__(
        self,
        lam: float,
        l1_ratio: float = 0.5,
        ties: Ties = "breslow",
        n_path: int = 20,
        tol: float = 1e-8,
    ) -> None:
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.ties = ties
        self.n_path = n_path
        self.tol = tol

    def fit(self, X: ArrayLike, time: ArrayLike, event: ArrayLike) -> ElasticNetCox:
        X_arr, time_arr, event_arr = check_survival_data(X, time, event)
        mean, scale = standardisation(X_arr)
        Z = (X_arr - mean) / scale
        lambdas = warm_start_grid(
            Z, time_arr, event_arr, self.lam, self.l1_ratio, self.ties, self.n_path
        )
        path = elastic_net_path(
            Z,
            time_arr,
            event_arr,
            l1_ratio=self.l1_ratio,
            lambdas=lambdas,
            ties=self.ties,
            tol=self.tol,
        )
        self.path_ = path
        self.coef_ = path.coefs[-1] / scale
        self.baseline_ = breslow_estimator(X_arr @ self.coef_, time_arr, event_arr)
        return self


def standardisation(X: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Column means and standard deviations (ddof = 0); constant columns get scale 1."""
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return mean, scale


def warm_start_grid(Z, time, event, lam, l1_ratio, ties, n_path) -> NDArray[np.float64]:
    """Log-spaced decreasing grid from ``lambda_max`` to ``lam`` (ending exactly at ``lam``)."""
    from survopt.elasticnet import lambda_max

    lam_max = lambda_max(Z, time, event, l1_ratio, ties)
    if lam >= lam_max:
        return np.array([lam])
    return np.geomspace(lam_max, lam, n_path)
