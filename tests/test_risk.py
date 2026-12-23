import numpy as np
import pytest

from asset_allocation import risk as K

# Mean 2%. Distances from it: 8, -7, 2, -3 points. Their squares sum to 0.0126.
R = [0.10, -0.05, 0.04, -0.01]
# Mean 1%. Distances 5, -3, 2, -4 points, squares sum to 0.0054.
B = [0.06, -0.02, 0.03, -0.03]
# Volatilities 20% and 10%, correlation 0.3.
COV = np.array([[0.04, 0.006], [0.006, 0.01]])
W = np.array([0.6, 0.4])


def test_measures_of_one_series():
    assert K.volatility(R) == pytest.approx(np.sqrt(0.0126 / 3))
    assert K.volatility(R, 12) == pytest.approx(np.sqrt(0.0126 / 3 * 12))
    assert K.mean_absolute_deviation(R) == pytest.approx((0.08 + 0.07 + 0.02 + 0.03) / 4)
    # Below zero: -5% and -1%. sqrt((0.0025 + 0.0001) / 4) = 2.5495%.
    assert K.downside_deviation(R) == pytest.approx(0.02549510)
    assert K.downside_deviation(R, target=[0.12, -0.06, 0.04, -0.02]) == pytest.approx(
        0.01
    )  # only the first is short, by 2 points
    assert K.coefficient_of_variation(R) == pytest.approx(0.06480741 / 0.02)
    # Cubes: 0.000512 - 0.000343 + 0.000008 - 0.000027 = 0.00015, over 4 and over s^3 = 0.000272191.
    assert K.skewness(R) == pytest.approx(0.137771, abs=1e-5)
    # Fourth powers sum to 0.00006594, over 4 and over s^4 = 0.00001764, less 3.
    assert K.excess_kurtosis(R) == pytest.approx(0.0000164850 / 0.00001764 - 3)


def test_two_series():
    # Products of the distances: 0.0040 + 0.0021 + 0.0004 + 0.0012 = 0.0077.
    assert K.covariance(R, B) == pytest.approx(0.0077 / 3)
    assert K.beta(R, B) == pytest.approx(0.0077 / 0.0054)
    assert K.correlation(R, B) == pytest.approx(0.0077 / np.sqrt(0.0126 * 0.0054))


def test_drawdowns():
    # From 120 to 90 is a 25% fall, and it takes until 130 to pass the old peak: two dates under water.
    values = [100, 120, 90, 110, 130]
    assert K.drawdowns(values) == pytest.approx([0, 0, -0.25, 110 / 120 - 1, 0])
    assert K.max_drawdown(values) == pytest.approx(0.25)
    assert K.longest_drawdown(values) == 2
    assert K.max_drawdown([1, 2, 3]) == 0


def test_a_portfolio_of_two_assets():
    # 0.36 x 0.04 + 0.16 x 0.01 + 2 x 0.24 x 0.3 x 0.2 x 0.1 = 0.0144 + 0.0016 + 0.00288 = 0.01888.
    sigma = np.sqrt(0.01888)
    assert K.portfolio_return(W, [0.09, 0.05]) == pytest.approx(0.074)
    assert K.portfolio_volatility(W, COV) == pytest.approx(sigma)
    # The assets' own volatilities average 0.6 x 20% + 0.4 x 10% = 16%.
    assert K.diversification_ratio(W, COV) == pytest.approx(sigma / 0.16)
    # C w = (0.04 x 0.6 + 0.006 x 0.4, 0.006 x 0.6 + 0.01 x 0.4) = (0.0264, 0.0076).
    assert K.marginal_contribution(W, COV) == pytest.approx([0.0264 / sigma, 0.0076 / sigma])
    assert K.risk_contribution(W, COV) == pytest.approx([0.01584 / sigma, 0.00304 / sigma])
    assert K.risk_contribution(W, COV).sum() == pytest.approx(sigma)
    # Excess returns of 6% and 2% over the marginal contributions.
    assert K.excess_return_to_mctr(W, COV, [0.09, 0.05], 0.03) == pytest.approx(
        [0.06 * sigma / 0.0264, 0.02 * sigma / 0.0076]
    )


def test_value_at_risk_three_ways():
    # 1.644854 x 12% - 8% = 11.738%. The normal density at 1.644854 is 0.103136, over 0.05 is 2.062713.
    assert K.parametric_var(0.08, 0.12) == pytest.approx(0.1173824, abs=1e-6)
    assert K.parametric_cvar(0.08, 0.12) == pytest.approx(0.1675256, abs=1e-6)
    assert K.monte_carlo_var(0.08, 0.12) == pytest.approx(0.1173824, abs=0.001)
    # Ten returns at 85%: the worst 1.5 of them are -10% and half of -5%. (0.10 + 0.025) / 1.5 = 8.333%.
    ten = [-0.10, -0.05, 0.0, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]
    assert K.historical_cvar(ten, 0.85) == pytest.approx(0.125 / 1.5)
    assert K.historical_cvar(ten, 0.80) == pytest.approx(0.075)
    assert K.historical_var(ten, 0.90) == pytest.approx(0.055)  # 10% of the way through 9 gaps: -0.10 + 0.9 x 0.05


def test_value_at_risk_of_the_parts():
    z = 1.6448536
    total = z * np.sqrt(0.01888)
    assert K.component_var(W, COV).sum() == pytest.approx(total, abs=1e-7)
    assert K.marginal_var(W, COV)[0] == pytest.approx(z * 0.0264 / np.sqrt(0.01888), abs=1e-7)
    # All in the first asset: 1.644854 x (20% - 13.740%).
    assert K.incremental_var(W, [1, 0], COV) == pytest.approx(z * (0.2 - np.sqrt(0.01888)), abs=1e-7)
    # Ten points more in the first than a 50/50 benchmark: 0.01 x (0.04 + 0.01 - 2 x 0.006) = 0.00038.
    assert K.relative_var(W, [0.5, 0.5], COV) == pytest.approx(z * np.sqrt(0.00038), abs=1e-7)


def test_moving_volatility():
    # Start at 0.01^2. 0.94 x 0.0001 + 0.06 x 0.0001 = 0.0001, then 0.94 x 0.0001 + 0.06 x 0.0004 = 0.000118.
    assert K.ewma_variance([0.01, 0.02], start=1) == pytest.approx([0.0001, 0.000118])
    # Start at the mean square, 0.00025. 0.000001 + 0.1 x 0.0001 + 0.8 x 0.00025 = 0.000211,
    # then 0.000001 + 0.1 x 0.0004 + 0.8 x 0.000211 = 0.0002098.
    assert K.garch_filter([0.01, -0.02], 1e-6, 0.1, 0.8) == pytest.approx([0.000211, 0.0002098])
    # Long run 0.000001 / (1 - 0.9) = 0.00001. Tomorrow 0.00002, the day after 0.00001 + 0.9 x 0.00001 = 0.000019.
    assert K.garch_forecast(2e-5, 1e-6, 0.1, 0.8, 2) == pytest.approx(1.95e-5)


def test_garch_fit_finds_the_parameters_that_made_the_data():
    rng = np.random.default_rng(3)
    omega, alpha, beta = 2e-6, 0.08, 0.90
    v, r = omega / (1 - alpha - beta), []
    for z in rng.standard_normal(4000):
        r.append(np.sqrt(v) * z)
        v = omega + alpha * r[-1] ** 2 + beta * v
    _, a, b = K.garch_fit(r)
    assert a == pytest.approx(alpha, abs=0.03)
    assert b == pytest.approx(beta, abs=0.04)
