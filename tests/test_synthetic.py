"""The synthetic generator is reproducible and hits its configured censoring rate."""

import numpy as np
import pytest

from survopt.synthetic import simulate_cox

BETA = np.array([0.5, -0.5, 0.25, 0.0])


def test_same_seed_gives_identical_data():
    a = simulate_cox(200, BETA, rng=np.random.default_rng(7))
    b = simulate_cox(200, BETA, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.time, b.time)
    np.testing.assert_array_equal(a.event, b.event)


@pytest.mark.parametrize("shape", [1.0, 2.0])
@pytest.mark.parametrize("target", [0.1, 0.3, 0.6])
def test_censoring_rate_is_reproduced(shape, target):
    n = 20_000
    data = simulate_cox(n, BETA, rng=np.random.default_rng(1), shape=shape, censoring_rate=target)
    observed = 1.0 - data.event.mean()
    # The realised fraction is a mean of n independent Bernoulli(p_i) variables with
    # average p = target, so its standard deviation is at most sqrt(target(1-target)/n)
    # (about 0.0035 here). Five standard deviations: a false failure has probability < 1e-6.
    assert abs(observed - target) < 5 * np.sqrt(target * (1 - target) / n)


def test_no_censoring():
    data = simulate_cox(500, BETA, rng=np.random.default_rng(2), censoring_rate=0.0)
    assert data.event.all()


def test_exponential_baseline_has_the_right_distribution():
    # With beta = 0 and shape = 1, T ~ Exp(1 / scale): mean = scale.
    data = simulate_cox(
        50_000, np.zeros(2), rng=np.random.default_rng(3), scale=2.0, censoring_rate=0.0
    )
    se = 2.0 / np.sqrt(50_000)
    assert abs(data.event_time.mean() - 2.0) < 5 * se


def test_weibull_baseline_has_the_right_distribution():
    # With beta = 0, P(T > t) = exp(-(t / scale) ** shape); check at the median.
    shape, scale = 1.7, 3.0
    data = simulate_cox(
        50_000,
        np.zeros(1),
        rng=np.random.default_rng(4),
        shape=shape,
        scale=scale,
        censoring_rate=0.0,
    )
    median = scale * np.log(2.0) ** (1.0 / shape)
    frac = (data.event_time > median).mean()
    assert abs(frac - 0.5) < 5 * np.sqrt(0.25 / 50_000)


def test_hazard_ratio_is_encoded_in_beta():
    # A binary-like check: with one covariate and beta = log 2, the event-time
    # distribution conditional on x is Exp(rate = 2 ** x). E[T * exp(eta)] = 1.
    beta = np.array([np.log(2.0)])
    data = simulate_cox(50_000, beta, rng=np.random.default_rng(5), censoring_rate=0.0)
    scaled = data.event_time * np.exp(data.X @ beta)
    assert abs(scaled.mean() - 1.0) < 5 / np.sqrt(50_000)


def test_time_resolution_creates_ties_and_keeps_times_positive():
    data = simulate_cox(1000, BETA, rng=np.random.default_rng(6), time_resolution=0.5)
    assert np.all(data.time > 0)
    assert np.allclose(data.time / 0.5, np.round(data.time / 0.5))
    assert len(np.unique(data.time)) < 1000


def test_covariate_correlation():
    data = simulate_cox(20_000, np.zeros(3), rng=np.random.default_rng(8), rho=0.6)
    corr = np.corrcoef(data.X, rowvar=False)
    np.testing.assert_allclose(corr[0, 1], 0.6, atol=0.03)
    np.testing.assert_allclose(corr[0, 2], 0.36, atol=0.03)


@pytest.mark.parametrize(
    "kwargs",
    [{"censoring_rate": 1.0}, {"rho": 1.0}, {"shape": 0.0}, {"time_resolution": -1.0}],
)
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        simulate_cox(10, BETA, rng=np.random.default_rng(0), **kwargs)
