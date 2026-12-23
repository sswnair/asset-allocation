import numpy as np
import pytest

from asset_allocation import factors, goals
from asset_allocation import luck as L

R = [0.10, -0.05, 0.04, -0.01]


def test_goals():
    assert goals.required_return(100, 200, 10) == pytest.approx(0.0717735, abs=1e-7)  # 2^(1/10) - 1
    # 7% - 1.281552 x 12% / sqrt(10) = 2.137% with 90% confidence.
    assert goals.lowest_likely_return(0.07, 0.12, 10, 0.90) == pytest.approx(0.0213678, abs=1e-6)
    assert goals.lowest_likely_return(0.07, 0.12, 10, 0.50) == pytest.approx(0.07)
    assert goals.age_rule(40) == pytest.approx(0.8)
    assert goals.age_rule(10) == 1


def test_chance_of_a_return():
    # 8% expected with 15% volatility: log variance ln(1 + (0.15 / 1.08)^2) = 0.0191064 and log mean
    # ln 1.08 - 0.0095532 = 0.0674078. Above zero with probability N(0.0674078 / 0.138226) = 68.71%.
    assert goals.chance_of_return(0.08, 0.15, 1, 0.0) == pytest.approx(0.68710, abs=1e-4)
    assert goals.chance_of_return(0.08, 0.15, 25, 0.0) == pytest.approx(
        0.99263, abs=1e-4
    )  # five times as many deviations


def test_simulated_wealth():
    flat = goals.simulate_wealth(np.full((36, 2), 0.01), [0.5, 0.5], years=3, paths=10)
    assert flat[0] == pytest.approx([1, 1.01**12, 1.01**24, 1.01**36])
    varied = goals.simulate_wealth(np.random.default_rng(1).normal(0.005, 0.03, (120, 1)), [1.0], years=5, paths=400)
    assert varied.shape == (400, 6) and varied[:, -1].std() > 0


def test_regression_by_hand():
    # x = 0..3, y = 1, 3, 2, 4: slope 4 / 5 = 0.8, constant 2.5 - 0.8 x 1.5 = 1.3, R2 = 1 - 1.8 / 5 = 0.64.
    fit = L.regress([1, 3, 2, 4], [0, 1, 2, 3], lags=0)
    assert fit["alpha"] == pytest.approx(1.3)
    assert fit["betas"] == pytest.approx([0.8])
    assert fit["r2"] == pytest.approx(0.64)


def test_t_statistic_of_a_mean():
    # Without lags it is the classic 2% / (6.48074% / sqrt(4)).
    assert L.mean_t_stat(R, lags=0) == pytest.approx(0.02 / (np.sqrt(0.0126 / 3) / 2))
    # One lag at half weight: products of neighbors sum to -0.0056 - 0.0014 - 0.0006 = -0.0076, so
    # (0.0126 - 0.0076) / 16 x 4 / 3 = 0.000416667 and the standard error is 2.04124%.
    assert L.mean_t_stat(R, lags=1) == pytest.approx(0.02 / np.sqrt(0.005 / 16 * 4 / 3))


def test_probabilistic_sharpe_by_hand():
    # S = 0.02 / 0.0648074 = 0.308607, skew 0.137771 and kurtosis 0.934524, both from test_risk:
    # 1 - 0.042517 - 0.016363 x 0.095238 = 0.955925, and 0.308607 x sqrt(3) / sqrt(0.955925) = 0.546707.
    assert L.probabilistic_sharpe(R, 0.0) == pytest.approx(0.70771, abs=1e-4)
    assert L.probabilistic_sharpe(R, 0.308607) == pytest.approx(0.5, abs=1e-5)


def test_the_best_of_many_needs_a_higher_hurdle():
    # Ten strategies whose ratios have a standard deviation of 0.1: 0.1 x (0.422784 x 1.281552 + 0.577216 x 1.789320).
    spread = np.array([-1, 1] * 5) * 0.1 * np.sqrt(9 / 10)
    assert L.expected_best_sharpe(spread) == pytest.approx(0.15746, abs=1e-4)
    record = np.random.default_rng(2).normal(0.01, 0.04, 120)
    assert L.deflated_sharpe(record, spread) < L.probabilistic_sharpe(record, 0.0)


def test_comparing_two_sharpe_ratios():
    rng = np.random.default_rng(4)
    a = rng.normal(0.01, 0.03, 180)
    same = L.sharpe_difference(a, a, draws=500)
    assert same["difference"] == 0 and same["p"] == 1
    better = L.sharpe_difference(a, a - 0.008, draws=500)
    assert better["p"] < 0.01 and better["low"] > 0


def test_style_and_factor_risk():
    rng = np.random.default_rng(6)
    funds = rng.normal(0.005, [0.04, 0.01, 0.03], (120, 3))
    # A portfolio that is 30% of the first fund and 70% of the second is found again.
    assert factors.style_weights(funds @ [0.3, 0.7, 0.0], funds) == pytest.approx([0.3, 0.7, 0.0], abs=1e-6)
    noisy = funds @ [0.5, 0.2, -0.3] + rng.normal(0, 0.01, 120)
    split = factors.factor_risk(noisy, funds)
    assert split["factor_variance"] + split["specific_variance"] == pytest.approx(np.var(noisy, ddof=1))
    assert split["by_factor"].sum() == pytest.approx(split["factor_variance"])
    # 6% expected, growth 1 point better than expected at a sensitivity of 2, rates 0.5 worse at 3: 6 + 2 - 1.5.
    assert factors.macro_surprise_return(0.06, [2, 3], [0.01, -0.005]) == pytest.approx(0.065)
