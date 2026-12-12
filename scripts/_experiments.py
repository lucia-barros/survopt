"""Shared pieces of the phase-6 experiment scripts: models, evaluation grid, metrics.

Every model exposes ``fit(X, time, event)``, ``predict(X)`` (a risk score, larger
means earlier failure) and ``predict_survival(X, times)`` (shape (m, T)). The
reference implementations (lifelines, scikit-survival) are wrapped to the same
interface so that every model is evaluated by exactly the same SurvOpt metric code.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from survopt.data import SurvivalDataset, load_dataset
from survopt.evaluation import ElasticNetCV
from survopt.metrics import (
    concordance_harrell,
    concordance_uno,
    cumulative_dynamic_auc,
    integrated_brier_contributions,
    kaplan_meier,
)
from survopt.model import CoxPH

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

DATASET_NAMES = ["gbsg2", "whas500", "veterans", "rossi", "flchain"]
MODEL_NAMES = ["kaplan_meier", "lifelines_cox", "survopt_cox", "survopt_enet", "rsf"]

# Evaluation window: from the 10th to the 80th percentile of the event times of the
# whole dataset. Fixed per dataset before any split (it uses no model), so every
# fold and every model is scored on the same window.
GRID_QUANTILES = (0.10, 0.80)
GRID_SIZE = 20


def evaluation_grid(data: SurvivalDataset) -> tuple[np.ndarray, float]:
    """Return ``(times, tau)``: the IBS/AUC grid and the Uno truncation time."""
    lo, hi = np.quantile(data.time[data.event], GRID_QUANTILES)
    return np.linspace(lo, hi, GRID_SIZE), float(hi)


class KaplanMeierModel:
    """Covariate-free baseline: every subject gets the training Kaplan–Meier curve."""

    def fit(self, X, time, event):
        self.km_ = kaplan_meier(time, event)
        return self

    def predict(self, X):
        return np.zeros(X.shape[0])

    def predict_survival(self, X, times):
        return np.tile(self.km_(times), (X.shape[0], 1))


class LifelinesCox:
    """lifelines ``CoxPHFitter`` (Efron ties, Newton–Raphson), unpenalised.

    ``step_size=None`` keeps lifelines' default Newton step (0.95).
    """

    def __init__(self, step_size: float | None = None):
        self.step_size = step_size

    def fit(self, X, time, event):
        from lifelines import CoxPHFitter

        frame = pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])
        frame["time"], frame["event"] = time, event
        options = None if self.step_size is None else {"step_size": self.step_size}
        self.model_ = CoxPHFitter().fit(frame, "time", "event", fit_options=options)
        return self

    def _frame(self, X):
        return pd.DataFrame(X, columns=[f"x{j}" for j in range(X.shape[1])])

    def predict(self, X):
        return np.log(self.model_.predict_partial_hazard(self._frame(X)).to_numpy())

    def predict_survival(self, X, times):
        return self.model_.predict_survival_function(self._frame(X), times=times).to_numpy().T


class RandomSurvivalForest:
    """scikit-survival random survival forest with fixed, untuned hyperparameters."""

    def __init__(self, seed: int):
        self.seed = seed

    def fit(self, X, time, event):
        from sksurv.ensemble import RandomSurvivalForest as SksurvForest
        from sksurv.util import Surv

        self.model_ = SksurvForest(
            n_estimators=200,
            min_samples_leaf=15,
            max_features="sqrt",
            n_jobs=-1,
            random_state=self.seed,
        ).fit(X, Surv.from_arrays(event, time))
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_survival(self, X, times):
        return np.vstack([f(times) for f in self.model_.predict_survival_function(X)])


def make_model(name: str, seed: int):
    """Fresh, unfitted model ``name`` (one of :data:`MODEL_NAMES`)."""
    if name == "kaplan_meier":
        return KaplanMeierModel()
    if name == "lifelines_cox":
        return LifelinesCox()
    if name == "survopt_cox":
        return CoxPH(ties="efron")
    if name == "survopt_enet":
        # lambda chosen by inner 3-fold cross-validated partial likelihood, eq. (12.1).
        return ElasticNetCV(l1_ratio=0.5, n_lambdas=25, n_splits=3, seed=seed)
    if name == "rsf":
        return RandomSurvivalForest(seed)
    raise ValueError(f"unknown model {name!r}")


@dataclass
class Fitted:
    model: object
    fit_seconds: float


def fit_model(name: str, seed: int, data: SurvivalDataset, train: np.ndarray) -> Fitted:
    model = make_model(name, seed)
    start = _time.perf_counter()
    model.fit(data.X[train], data.time[train], data.event[train])
    return Fitted(model, _time.perf_counter() - start)


@dataclass
class TestPredictions:
    """Everything the metrics need about one fitted model on one test set."""

    train_time: np.ndarray
    train_event: np.ndarray
    time: np.ndarray
    event: np.ndarray
    risk: np.ndarray
    survival: np.ndarray
    times: np.ndarray
    tau: float

    def subset(self, index: np.ndarray) -> TestPredictions:
        return TestPredictions(
            self.train_time,
            self.train_event,
            self.time[index],
            self.event[index],
            self.risk[index],
            self.survival[index],
            self.times,
            self.tau,
        )


def predict_test(model, data, train, test, times, tau) -> TestPredictions:
    # The grid must lie in the test fold's follow-up range (docs/math.md §10.4);
    # grid points outside it (rare, small folds) are dropped for that fold only.
    test_time = data.time[test]
    times = times[(times >= test_time.min()) & (times < test_time.max())]
    return TestPredictions(
        data.time[train],
        data.event[train],
        data.time[test],
        data.event[test],
        model.predict(data.X[test]),
        model.predict_survival(data.X[test], times),
        times,
        tau,
    )


def harrell(p: TestPredictions) -> float:
    return concordance_harrell(p.time, p.event, p.risk).cindex


def uno(p: TestPredictions) -> float:
    return concordance_uno(p.train_time, p.train_event, p.time, p.event, p.risk, tau=p.tau).cindex


def ibs_terms(p: TestPredictions) -> np.ndarray:
    return integrated_brier_contributions(
        p.train_time, p.train_event, p.time, p.event, p.survival, p.times
    )


def mean_auc(p: TestPredictions) -> float:
    return cumulative_dynamic_auc(p.train_time, p.train_event, p.time, p.event, p.risk, p.times)[1]


def all_metrics(p: TestPredictions) -> dict[str, float]:
    """Harrell C, Uno C (truncated at tau), integrated Brier score, mean dynamic AUC."""
    constant = np.ptp(p.risk) == 0  # Kaplan–Meier: every pair tied, C = AUC = 0.5
    return {
        "harrell_c": harrell(p),
        "uno_c": uno(p),
        "ibs": float(ibs_terms(p).mean()),
        "mean_auc": 0.5 if constant else mean_auc(p),
    }


def load(name: str) -> SurvivalDataset:
    return load_dataset(name)
