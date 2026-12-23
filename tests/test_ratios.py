import numpy as np
import pytest

from asset_allocation import ratios as Q

# Four months. The averages are 2% and 1%, and Treasury bills pay 0.5% a month.
R = np.array([0.10, -0.05, 0.04, -0.01])
B = np.array([0.06, -0.02, 0.03, -0.03])
F = np.full(4, 0.005)
SD_R, SD_B = np.sqrt(0.0126 / 3), np.sqrt(0.0054 / 3)  # worked out in test_risk
BETA = 0.0077 / 0.0054


def test_reward_for_total_risk():
    # Excess returns of 1.5% for the portfolio and 0.5% for the benchmark.
    assert Q.sharpe_ratio(R, F, 1) == pytest.approx(0.015 / SD_R)
    assert Q.sharpe_ratio(R, F, 12) == pytest.approx(0.015 / SD_R * np.sqrt(12))
    assert Q.m_squared(R, B, F, 1) == pytest.approx(0.015 / SD_R * SD_B + 0.005)
    assert Q.m_squared_alpha(R, B, F, 1) == pytest.approx(0.015 / SD_R * SD_B + 0.005 - 0.01)


def test_reward_for_market_risk():
    assert Q.treynor_ratio(R, B, F, 1) == pytest.approx(0.015 / BETA)
    # 1.5% - 1.42593 x 0.5% = 0.78704%.
    assert Q.jensen_alpha(R, B, F, 1) == pytest.approx(0.00787037, abs=1e-8)
    assert Q.jensen_alpha(R, B, F, 12) == pytest.approx(0.00787037 * 12, abs=1e-7)
    # What beta leaves over: 0.0126 - 1.42593^2 x 0.0054 = 0.00162037, over 4 - 2.
    assert Q.residual_risk(R, B, F, 1) == pytest.approx(np.sqrt(0.00162037 / 2), abs=1e-7)
    assert Q.appraisal_ratio(R, B, F, 1) == pytest.approx(0.276504, abs=1e-5)


def test_reward_for_downside_risk():
    # Short of 0.5% by 5.5 and 1.5 points: sqrt((0.003025 + 0.000225) / 4) = 2.85044%.
    assert Q.sortino_ratio(R, F, 1) == pytest.approx(0.015 / 0.0285044, abs=1e-5)
    # Expected 8%, volatility 12%, and 2% needed: (8 - 2) / 12 = 0.5, a 30.85% chance of falling short.
    assert Q.roy_safety_first(0.08, 0.02, 0.12) == pytest.approx(0.5)
    assert Q.shortfall_probability(0.08, 0.02, 0.12) == pytest.approx(0.3085375, abs=1e-6)
    # As four quarters: 1.1 x 0.95 x 1.04 x 0.99 - 1 = 7.5932% in the year, against a 5% fall from the peak.
    assert Q.mar_ratio(R, 4) == pytest.approx(0.0759320 / 0.05, abs=1e-5)
    assert Q.mar_ratio([0.01, 0.02], 1) == float("inf")
    # Gains average 7% and losses 3%.
    assert Q.gain_to_loss(R) == pytest.approx(7 / 3)


def test_calmar_looks_at_three_years_only():
    crash_then_calm = np.concatenate([[-0.5], np.tile([0.02, -0.01], 18)])
    assert Q.calmar_ratio(crash_then_calm) == pytest.approx(Q.mar_ratio(np.tile([0.02, -0.01], 18)))
    assert Q.mar_ratio(crash_then_calm) < 0


def test_against_a_benchmark():
    # Differences of 4, -3, 1 and 2 points: mean 1%, squares around it 0.0009 + 0.0016 + 0 + 0.0001 = 0.0026.
    te = np.sqrt(0.0026 / 3)
    assert Q.active_return(R, B, 1) == pytest.approx(0.01)
    assert Q.tracking_error(R, B, 1) == pytest.approx(te)
    assert Q.information_ratio(R, B, 1) == pytest.approx(0.01 / te)
    assert Q.batting_average(R, B) == pytest.approx(0.75)
    # Benchmark up in months 1 and 3: sqrt(1.10 x 1.04) - 1 = 6.95793% against sqrt(1.06 x 1.03) - 1 = 4.48923%.
    assert Q.upside_capture(R, B) == pytest.approx(0.0695793 / 0.0448923, abs=1e-4)
    # Down in months 2 and 4: sqrt(0.95 x 0.99) - 1 = -3.02062% against sqrt(0.98 x 0.97) - 1 = -2.50128%.
    assert Q.downside_capture(R, B) == pytest.approx(0.0302062 / 0.0250128, abs=1e-4)
    assert Q.capture_ratio(R, B) == pytest.approx(1.28343, abs=1e-3)


def test_the_benchmark_scores_neutral_against_itself():
    assert Q.jensen_alpha(B, B, F) == pytest.approx(0.0, abs=1e-12)
    assert Q.m_squared_alpha(B, B, F) == pytest.approx(0.0, abs=1e-12)
    assert Q.upside_capture(B, B) == pytest.approx(1.0)
