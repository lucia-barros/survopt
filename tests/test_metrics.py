"""Every metric equals scikit-survival (or lifelines) on the same inputs."""

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from survopt.data import load_dataset
from survopt.metrics import (
    brier_score,
    calibration_at_horizon,
    censoring_kaplan_meier,
    concordance_harrell,
    concordance_uno,
    cumulative_dynamic_auc,
    integrated_brier_contributions,
    integrated_brier_score,
    kaplan_meier,
)
from survopt.model import CoxPH

sksurv_metrics = pytest.importorskip("sksurv.metrics")
from sksurv.nonparametric import (  # noqa: E402
    CensoringDistributionEstimator,
    kaplan_meier_estimator,
)
from sksurv.util import Surv  # noqa: E402


def random_survival(seed, n, n_times=6, n_risks=None):
    rng = np.random.default_rng(seed)
    time = rng.integers(1, n_times + 1, size=n).astype(float)  # many tied times
    event = rng.random(n) < 0.6
    event[rng.integers(n)] = True
    risk = rng.normal(size=n) if n_risks is None else rng.integers(0, n_risks, n).astype(float)
    return time, event, risk


def split_problem(name, seed=0):
    """A train/test split of a real dataset with Cox predictions fitted on train."""
    data = load_dataset(name)
    rng = np.random.default_rng(seed)
    test = rng.random(data.n_samples) < 0.3
    # G is estimated on train and is undefined beyond the last training time, so test
    # subjects must not outlive every training subject (scikit-survival raises too).
    test &= data.time < data.time[~test].max()
    train = ~test
    model = CoxPH().fit(data.X[train], data.time[train], data.event[train])
    # Evaluation grid inside the test follow-up and where G (train) is positive.
    lo, hi = np.quantile(data.time[test & data.event], [0.1, 0.8])
    grid = np.linspace(lo, hi, 15)
    return data, train, test, model, grid


# --- Kaplan–Meier ----------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(2, 60))
def test_kaplan_meier_matches_scikit_survival(seed, n):
    time, event, _ = random_survival(seed, n)
    times_ref, surv_ref = kaplan_meier_estimator(event, time)
    np.testing.assert_allclose(kaplan_meier(time, event)(times_ref), surv_ref, rtol=1e-13)


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(2, 60))
def test_censoring_distribution_matches_scikit_survival(seed, n):
    time, event, _ = random_survival(seed, n)
    ref = CensoringDistributionEstimator().fit(Surv.from_arrays(event, time))
    grid = np.unique(time)
    np.testing.assert_allclose(
        censoring_kaplan_meier(time, event)(grid), ref.predict_proba(grid), rtol=1e-13
    )


def test_kaplan_meier_matches_lifelines():
    from lifelines import KaplanMeierFitter

    data = load_dataset("veterans")
    ref = KaplanMeierFitter().fit(data.time, data.event)
    times = ref.survival_function_.index.to_numpy()
    np.testing.assert_allclose(
        kaplan_meier(data.time, data.event)(times), ref.survival_function_.iloc[:, 0], rtol=1e-12
    )


# --- concordance -----------------------------------------------------------------------


@settings(max_examples=100, deadline=None)
@given(st.integers(0, 2**31 - 1), st.integers(2, 60), st.sampled_from([None, 3]))
def test_harrell_matches_scikit_survival_including_ties(seed, n, n_risks):
    time, event, risk = random_survival(seed, n, n_risks=n_risks)  # ties in time and risk
    from sksurv.exceptions import NoComparablePairException

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ref = sksurv_metrics.concordance_index_censored(event, time, risk)
        except NoComparablePairException:
            ref = (np.nan,)
    if np.isnan(ref[0]):
        # No comparable pairs: scikit-survival returns NaN with a warning; SurvOpt
        # raises instead (no silent NaN). This is a deliberate difference.
        with pytest.raises(ValueError, match="no comparable pairs"):
            concordance_harrell(time, event, risk)
        return
    ours = concordance_harrell(time, event, risk)
    assert ours.cindex == pytest.approx(ref[0], rel=1e-12)
    assert (ours.concordant, ours.discordant, ours.tied_risk) == tuple(ref[1:4])


@pytest.mark.parametrize("name", ["gbsg2", "whas500", "flchain"])
def test_harrell_on_real_predictions(name):
    data, _, test, model, _ = split_problem(name)
    risk = model.predict(data.X[test])
    ref = sksurv_metrics.concordance_index_censored(data.event[test], data.time[test], risk)
    assert concordance_harrell(data.time[test], data.event[test], risk).cindex == pytest.approx(
        ref[0], rel=1e-12
    )


@pytest.mark.parametrize("use_tau", [False, True])
@pytest.mark.parametrize("name", ["gbsg2", "whas500", "veterans", "rossi"])
def test_uno_matches_scikit_survival(name, use_tau):
    data, train, test, model, grid = split_problem(name)
    risk = model.predict(data.X[test])
    y_train = Surv.from_arrays(data.event[train], data.time[train])
    y_test = Surv.from_arrays(data.event[test], data.time[test])
    tau = float(grid[-1]) if use_tau else None
    ref = sksurv_metrics.concordance_index_ipcw(y_train, y_test, risk, tau=tau)
    ours = concordance_uno(
        data.time[train], data.event[train], data.time[test], data.event[test], risk, tau=tau
    )
    assert ours.cindex == pytest.approx(ref[0], rel=1e-12)


# --- AUC, Brier ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["gbsg2", "whas500", "veterans", "rossi"])
def test_cumulative_dynamic_auc_matches_scikit_survival(name):
    data, train, test, model, grid = split_problem(name)
    y_train = Surv.from_arrays(data.event[train], data.time[train])
    y_test = Surv.from_arrays(data.event[test], data.time[test])
    risk = model.predict(data.X[test])
    ref_auc, ref_mean = sksurv_metrics.cumulative_dynamic_auc(y_train, y_test, risk, grid)
    auc, mean = cumulative_dynamic_auc(
        data.time[train], data.event[train], data.time[test], data.event[test], risk, grid
    )
    np.testing.assert_allclose(auc, ref_auc, rtol=1e-12)
    assert mean == pytest.approx(ref_mean, rel=1e-12)
    # Time-varying risk scores (one column per time): use predicted cumulative hazard.
    risk_2d = model.predict_cumulative_hazard(data.X[test], grid)
    ref_auc2, _ = sksurv_metrics.cumulative_dynamic_auc(y_train, y_test, risk_2d, grid)
    auc2, _ = cumulative_dynamic_auc(
        data.time[train], data.event[train], data.time[test], data.event[test], risk_2d, grid
    )
    np.testing.assert_allclose(auc2, ref_auc2, rtol=1e-12)


def test_auc_with_tied_risk_scores():
    rng = np.random.default_rng(5)
    time = rng.integers(1, 30, 200).astype(float)
    event = rng.random(200) < 0.7
    risk = rng.integers(0, 4, 200).astype(float)  # heavy ties in risk
    event[time == time.max()] = True  # keeps G > 0 at the last time (else both raise)
    y = Surv.from_arrays(event, time)
    grid = np.array([5.0, 10.0, 15.0, 20.0])
    ref, _ = sksurv_metrics.cumulative_dynamic_auc(y, y, risk, grid)
    ours, _ = cumulative_dynamic_auc(time, event, time, event, risk, grid)
    np.testing.assert_allclose(ours, ref, rtol=1e-12)


@pytest.mark.parametrize("name", ["gbsg2", "whas500", "veterans", "rossi"])
def test_brier_and_integrated_brier_match_scikit_survival(name):
    data, train, test, model, grid = split_problem(name)
    y_train = Surv.from_arrays(data.event[train], data.time[train])
    y_test = Surv.from_arrays(data.event[test], data.time[test])
    surv = model.predict_survival(data.X[test], grid)
    _, ref_bs = sksurv_metrics.brier_score(y_train, y_test, surv, grid)
    _, bs = brier_score(
        data.time[train], data.event[train], data.time[test], data.event[test], surv, grid
    )
    np.testing.assert_allclose(bs, ref_bs, rtol=1e-12)
    ref_ibs = sksurv_metrics.integrated_brier_score(y_train, y_test, surv, grid)
    ibs = integrated_brier_score(
        data.time[train], data.event[train], data.time[test], data.event[test], surv, grid
    )
    assert ibs == pytest.approx(ref_ibs, rel=1e-12)


def test_brier_score_of_perfect_knowledge_is_zero_without_censoring():
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.ones(4, bool)
    grid = np.array([1.5, 2.5])
    surv = (time[:, None] > grid[None, :]).astype(float)  # true survival indicators
    _, bs = brier_score(time, event, time, event, surv, grid)
    np.testing.assert_array_equal(bs, 0.0)


# --- calibration -----------------------------------------------------------------------


def test_calibration_groups_use_kaplan_meier():
    from lifelines import KaplanMeierFitter

    data, _, test, model, grid = split_problem("gbsg2")
    horizon = float(grid[len(grid) // 2])
    s = model.predict_survival(data.X[test], [horizon])[:, 0]
    cal = calibration_at_horizon(data.time[test], data.event[test], s, horizon, n_groups=5)
    assert cal.group_size.sum() == test.sum()
    order = np.argsort(1 - s, kind="stable")
    for g, idx in enumerate(np.array_split(order, 5)):
        km = KaplanMeierFitter().fit(data.time[test][idx], data.event[test][idx])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            expected = 1 - km.predict(horizon)
        assert cal.observed_risk[g] == pytest.approx(expected, rel=1e-12)
        assert cal.predicted_risk[g] == pytest.approx(np.mean(1 - s[idx]), rel=1e-12)
    assert 0 <= cal.mean_absolute_error <= 1


# --- input checks ----------------------------------------------------------------------


def test_metrics_reject_bad_inputs():
    time, event, risk = random_survival(0, 20)
    with pytest.raises(ValueError, match="risk"):
        concordance_harrell(time, event, risk[:-1])
    with pytest.raises(ValueError, match="evaluation times"):
        cumulative_dynamic_auc(time, event, time, event, risk, [time.max()])
    with pytest.raises(ValueError, match="no comparable pairs"):
        concordance_harrell(np.array([1.0, 2.0]), np.array([False, True]), np.array([0.0, 1.0]))


def test_subjects_followed_beyond_training_do_not_need_censoring_weights():
    """G(y_i) is used only for events inside the window, eq. (10.5)-(10.6)."""
    rng = np.random.default_rng(11)
    train_time = rng.exponential(1.0, 80) + 0.01
    train_event = rng.random(80) < 0.7
    time = rng.exponential(1.0, 40) + 0.01
    event = rng.random(40) < 0.7
    time[0] = 0.5 * train_time.max()  # alive throughout the window below
    times = np.quantile(train_time, [0.2, 0.3, 0.4, 0.5])
    time[0] = max(time[0], times[-1] + 0.01)
    surv = np.exp(-np.outer(rng.uniform(0.5, 2.0, 40), times))
    risk = rng.normal(size=40)
    args = (train_time, train_event)
    before = (
        brier_score(*args, time, event, surv, times)[1],
        integrated_brier_contributions(*args, time, event, surv, times),
        cumulative_dynamic_auc(*args, time, event, risk, times)[0],
    )
    moved = time.copy()
    moved[0] = 10.0 * train_time.max()  # now beyond the last training time
    after = (
        brier_score(*args, moved, event, surv, times)[1],
        integrated_brier_contributions(*args, moved, event, surv, times),
        cumulative_dynamic_auc(*args, moved, event, risk, times)[0],
    )
    for a, b in zip(before, after, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-14)
