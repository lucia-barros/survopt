"""Loaders for the public survival datasets shipped with scikit-survival and lifelines.

Every loader returns a :class:`SurvivalDataset` whose arrays have passed
:func:`survopt._validation.check_survival_data`. Categorical covariates are
dummy-coded against their first level (reference coding). Any row or column that a
loader removes is removed by an explicit, documented rule and counted in
``SurvivalDataset.n_excluded``; nothing is dropped silently.

The reference libraries are optional dependencies, imported only inside the loaders.
Sources, sizes, censoring rates and citations are listed in ``data/README.md``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from survopt._validation import check_survival_data


@dataclass(frozen=True)
class SurvivalDataset:
    """A validated right-censored survival dataset.

    Attributes
    ----------
    name : str
        Short identifier, e.g. ``"gbsg2"``.
    X : ndarray of float64, shape (n, p)
        Covariates after dummy coding.
    time : ndarray of float64, shape (n,)
        Observed time (strictly positive); units given in ``time_unit``.
    event : ndarray of bool, shape (n,)
        ``True`` = event observed, ``False`` = right-censored.
    feature_names : tuple of str, length p
    time_unit : str
    n_excluded : int
        Rows removed by the loader's documented exclusion rules.
    notes : str
        What the loader did to the raw data.
    """

    name: str
    X: NDArray[np.float64]
    time: NDArray[np.float64]
    event: NDArray[np.bool_]
    feature_names: tuple[str, ...]
    time_unit: str
    n_excluded: int = 0
    notes: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def censoring_rate(self) -> float:
        """Fraction of observations that are right-censored."""
        return float(1.0 - self.event.mean())


def encode_covariates(frame) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Dummy-code categorical columns of a pandas DataFrame (reference = first level).

    Numeric columns are kept as they are. Raises ``ValueError`` on object columns,
    so that an unexpected string column is never silently encoded.
    """
    import pandas as pd

    pieces = []
    for column in frame.columns:
        values = frame[column]
        if isinstance(values.dtype, pd.CategoricalDtype):
            dummies = pd.get_dummies(values, prefix=column, drop_first=True, dtype=float)
            pieces.append(dummies)
        elif pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            pieces.append(values.astype(float).to_frame())
        else:
            raise ValueError(f"column {column!r} has unsupported dtype {values.dtype}")
    encoded = pd.concat(pieces, axis=1)
    return encoded.to_numpy(dtype=float), tuple(str(c) for c in encoded.columns)


def _from_sksurv(name: str, loader_name: str, time_unit: str) -> SurvivalDataset:
    import sksurv.datasets

    frame, y = getattr(sksurv.datasets, loader_name)()
    event_field, time_field = y.dtype.names
    X, names = encode_covariates(frame)
    X, time, event = check_survival_data(X, y[time_field], y[event_field])
    return SurvivalDataset(
        name=name,
        X=X,
        time=time,
        event=event,
        feature_names=names,
        time_unit=time_unit,
        notes=f"scikit-survival {loader_name}(); categorical columns dummy-coded.",
    )


def load_gbsg2() -> SurvivalDataset:
    """German Breast Cancer Study Group 2 (n = 686, recurrence-free survival, days)."""
    return _from_sksurv("gbsg2", "load_gbsg2", "days")


def load_whas500() -> SurvivalDataset:
    """Worcester Heart Attack Study, 500-patient subset (n = 500, days)."""
    return _from_sksurv("whas500", "load_whas500", "days")


def load_veterans() -> SurvivalDataset:
    """Veterans' Administration lung cancer trial (n = 137, days)."""
    return _from_sksurv("veterans", "load_veterans_lung_cancer", "days")


def load_flchain() -> SurvivalDataset:
    """Serum free light chain study (Olmsted County), cleaned for complete-case analysis.

    Exclusion rules, applied in this order and counted in ``n_excluded``:

    1. columns dropped: ``chapter`` (cause of death; recorded only for those who
       died, so it leaks the outcome), ``flc.grp`` (a decile grouping of
       ``kappa + lambda``, redundant with them), ``sample.yr`` (calendar year);
    2. rows with follow-up time 0 removed (the Cox model needs ``time > 0``);
    3. rows with missing ``creatinine`` removed (complete-case analysis).
    """
    import sksurv.datasets

    frame, y = sksurv.datasets.load_flchain()
    frame = frame.drop(columns=["chapter", "flc.grp", "sample.yr"])
    keep = (y["futime"] > 0) & frame["creatinine"].notna().to_numpy()
    n_excluded = int((~keep).sum())
    X, names = encode_covariates(frame.loc[keep])
    X, time, event = check_survival_data(X, y["futime"][keep], y["death"][keep])
    return SurvivalDataset(
        name="flchain",
        X=X,
        time=time,
        event=event,
        feature_names=names,
        time_unit="days",
        n_excluded=n_excluded,
        notes="dropped chapter, flc.grp, sample.yr; removed futime == 0 and missing creatinine.",
    )


def load_rossi() -> SurvivalDataset:
    """Rossi et al. recidivism data from lifelines (n = 432, weeks)."""
    from lifelines.datasets import load_rossi as _load

    frame = _load()
    covariates = frame.drop(columns=["week", "arrest"])
    X, names = encode_covariates(covariates)
    X, time, event = check_survival_data(X, frame["week"], frame["arrest"].to_numpy() == 1)
    return SurvivalDataset(
        name="rossi",
        X=X,
        time=time,
        event=event,
        feature_names=names,
        time_unit="weeks",
        notes="lifelines load_rossi(); arrest == 1 is the event.",
    )


DATASETS: dict[str, Callable[[], SurvivalDataset]] = {
    "gbsg2": load_gbsg2,
    "whas500": load_whas500,
    "veterans": load_veterans,
    "flchain": load_flchain,
    "rossi": load_rossi,
}


def load_dataset(name: str) -> SurvivalDataset:
    """Load a dataset by name; see :data:`DATASETS` for the available names."""
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; available: {sorted(DATASETS)}")
    return DATASETS[name]()
