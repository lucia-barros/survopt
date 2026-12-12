"""The O(n log n) risk-set sums equal the naive O(n K) oracle (math.md §5)."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from survopt.risksets import build_risk_sets, event_group_sums, risk_set_sums
from tests import oracles


def _fast_sums(time, event, w):
    rs = build_risk_sets(time, event)
    return risk_set_sums(w, rs), event_group_sums(w, rs)


def _check(time, event, w):
    S0, T0 = _fast_sums(time, event, w)
    S0_ref, T0_ref = oracles.risk_set_sums(time, event, w)
    np.testing.assert_allclose(S0, S0_ref, rtol=1e-12, atol=0)
    np.testing.assert_allclose(T0, T0_ref, rtol=1e-12, atol=0)


@settings(max_examples=200, deadline=None)
@given(
    st.integers(1, 40).flatmap(
        lambda n: st.tuples(
            st.lists(st.integers(1, 4), min_size=n, max_size=n),  # heavy ties
            st.lists(st.booleans(), min_size=n, max_size=n),
            st.lists(st.floats(0.01, 100.0), min_size=n, max_size=n),
        )
    )
)
def test_matches_oracle_on_random_heavily_tied_data(data):
    time, event, w = (np.array(v) for v in data)
    _check(time.astype(float), event.astype(bool), w)


@pytest.mark.parametrize(
    "time, event",
    [
        (np.full(6, 3.0), np.ones(6, bool)),  # all tied, all events
        (np.full(6, 3.0), np.array([1, 0, 1, 0, 1, 1], bool)),  # all tied, mixed
        (np.arange(1.0, 8.0), np.array([1, 0, 1, 1, 0, 1, 1], bool)),  # no ties
        (np.array([2.0, 1.0, 3.0, 2.0]), np.zeros(4, bool)),  # all censored
        (np.array([2.0, 1.0, 3.0, 2.0]), np.array([0, 0, 1, 0], bool)),  # single event
        (np.array([5.0]), np.array([True])),  # one observation
    ],
)
def test_matches_oracle_on_edge_cases(time, event):
    w = np.random.default_rng(0).uniform(0.1, 3.0, size=time.shape[0])
    _check(time, event, w)


def test_censored_at_event_time_is_in_the_risk_set():
    # Observation 1 is censored at t = 2, when observation 0 fails: it must be at risk.
    time = np.array([2.0, 2.0, 5.0])
    event = np.array([True, False, True])
    S0, T0 = _fast_sums(time, event, np.array([1.0, 10.0, 100.0]))
    np.testing.assert_array_equal(S0, [111.0, 100.0])
    np.testing.assert_array_equal(T0, [1.0, 100.0])


def test_structure_fields_on_a_hand_example():
    # Five patients: deaths at 2 (two tied), 4; censored at 2 and 6. See walkthrough 01.
    time = np.array([4.0, 2.0, 6.0, 2.0, 2.0])
    event = np.array([True, True, False, False, True])
    rs = build_risk_sets(time, event, ties="efron")
    np.testing.assert_array_equal(rs.event_times, [2.0, 4.0])
    np.testing.assert_array_equal(rs.n_events, [2, 1])
    np.testing.assert_array_equal(rs.start, [0, 3])
    np.testing.assert_array_equal(rs.group_of, [1, 0, -1, -1, 0])
    np.testing.assert_array_equal(rs.n_event_times_upto, [2, 1, 2, 1, 1])
    np.testing.assert_array_equal(rs.pair_group, [0, 0, 1])
    np.testing.assert_allclose(rs.pair_c, [0.0, 0.5, 0.0])


def test_vector_valued_sums():
    rng = np.random.default_rng(1)
    time = rng.integers(1, 5, 30).astype(float)
    event = rng.random(30) < 0.6
    V = rng.normal(size=(30, 3))
    rs = build_risk_sets(time, event)
    S = risk_set_sums(V, rs)
    for k, tau in enumerate(rs.event_times):
        np.testing.assert_allclose(S[k], V[time >= tau].sum(axis=0), rtol=1e-12, atol=1e-12)


def test_unknown_tie_method_is_rejected():
    with pytest.raises(ValueError, match="ties"):
        build_risk_sets(np.ones(2), np.ones(2, bool), ties="exact")
