"""The validators reject every kind of invalid survival data with a clear error."""

import numpy as np
import pytest

from survopt._validation import (
    SurvivalDataError,
    check_coefficients,
    check_survival_data,
    check_time_event,
)


def _valid():
    X = np.arange(12.0).reshape(4, 3)
    time = np.array([1.0, 2.0, 2.0, 5.0])
    event = np.array([True, False, True, True])
    return X, time, event


def test_valid_input_is_returned_as_float64_and_bool():
    X, time, event = check_survival_data(*_valid())
    assert X.dtype == np.float64 and time.dtype == np.float64 and event.dtype == np.bool_


def test_integer_covariates_and_times_are_widened_to_float():
    X, time, event = _valid()
    X2, time2, _ = check_survival_data(X.astype(int), time.astype(int), event)
    np.testing.assert_array_equal(X2, X)
    assert time2.dtype == np.float64


@pytest.mark.parametrize("bad_time", [0.0, -1.0])
def test_non_positive_times_are_rejected(bad_time):
    X, time, event = _valid()
    time[2] = bad_time
    with pytest.raises(SurvivalDataError, match="strictly positive"):
        check_survival_data(X, time, event)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_or_infinite_times_are_rejected(bad):
    _, time, event = _valid()
    time[0] = bad
    with pytest.raises(SurvivalDataError, match="non-finite"):
        check_time_event(time, event)


def test_missing_covariates_are_rejected():
    X, time, event = _valid()
    X[1, 2] = np.nan
    with pytest.raises(SurvivalDataError, match="X contains 1 missing"):
        check_survival_data(X, time, event)


@pytest.mark.parametrize(
    "bad_event", [np.array([1, 0, 1, 1]), np.array([1.0, 0.0, 1.0, 1.0]), np.array(["a"] * 4)]
)
def test_non_boolean_events_are_rejected(bad_event):
    X, time, _ = _valid()
    with pytest.raises(SurvivalDataError, match="boolean"):
        check_survival_data(X, time, bad_event)


def test_boolean_times_are_rejected():
    _, _, event = _valid()
    with pytest.raises(SurvivalDataError, match="numeric"):
        check_time_event(np.array([True, True, False, True]), event)


def test_length_mismatches_are_rejected():
    X, time, event = _valid()
    with pytest.raises(SurvivalDataError, match="same length"):
        check_time_event(time[:3], event)
    with pytest.raises(SurvivalDataError, match="rows"):
        check_survival_data(X[:3], time, event)


def test_wrong_dimensions_are_rejected():
    X, time, event = _valid()
    with pytest.raises(SurvivalDataError, match="2-dimensional"):
        check_survival_data(X[:, 0], time, event)
    with pytest.raises(SurvivalDataError, match="1-dimensional"):
        check_time_event(time[:, None], event)


def test_empty_input_is_rejected():
    with pytest.raises(SurvivalDataError, match="empty"):
        check_time_event(np.array([]), np.array([], dtype=bool))


def test_coefficients_length_is_checked():
    with pytest.raises(SurvivalDataError, match="expected 3"):
        check_coefficients(np.zeros(2), 3)
