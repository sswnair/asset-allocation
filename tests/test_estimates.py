import numpy as np
import pytest

from asset_allocation import estimates as E


def test_shrinkage_against_the_paper_written_out_in_loops():
    x = np.random.default_rng(7).normal(size=(60, 4)) @ np.array(
        [[1, 0.4, 0, 0], [0, 1, 0.3, 0], [0, 0, 0.5, 0.2], [0, 0, 0, 2.0]]
    )
    t, n = x.shape
    y = x - x.mean(axis=0)
    s = y.T @ y / t
    cor = [s[i, j] / np.sqrt(s[i, i] * s[j, j]) for i in range(n) for j in range(n) if i != j]
    rbar = np.mean(cor)
    f = np.array([[s[i, i] if i == j else rbar * np.sqrt(s[i, i] * s[j, j]) for j in range(n)] for i in range(n)])
    pi = np.array([[np.mean((y[:, i] * y[:, j] - s[i, j]) ** 2) for j in range(n)] for i in range(n)])

    def theta(i, j):
        return np.mean((y[:, i] ** 2 - s[i, i]) * (y[:, i] * y[:, j] - s[i, j]))

    rho = sum(pi[i, i] for i in range(n)) + sum(
        rbar / 2 * (np.sqrt(s[j, j] / s[i, i]) * theta(i, j) + np.sqrt(s[i, i] / s[j, j]) * theta(j, i))
        for i in range(n)
        for j in range(n)
        if i != j
    )
    d = np.clip((pi.sum() - rho) / ((f - s) ** 2).sum() / t, 0, 1)
    cov, share = E.ledoit_wolf(x)
    assert share == pytest.approx(d)
    assert np.allclose(cov, d * f + (1 - d) * s)
    assert np.allclose(np.diag(cov), np.diag(s))


def test_shrinkage_of_two_assets_changes_nothing():
    # With one correlation, its average is itself.
    x = np.array([[0.01, 0.02], [-0.02, 0.01], [0.03, -0.01], [0.0, 0.0]])
    assert np.allclose(E.ledoit_wolf(x)[0], np.cov(x, rowvar=False, ddof=0))


def test_jorion_by_hand():
    # Two assets with variance 0.01 and means of 2% and 0%: the lowest risk mix earns 1%.
    # The gaps give 2 x 0.01^2 / 0.01 = 0.02, and d = 4 / (4 + 12 x 0.02) = 0.943396.
    means, d = E.jorion([0.02, 0.0], np.diag([0.01, 0.01]), 12)
    assert d == pytest.approx(4 / 4.24)
    assert means == pytest.approx([0.01 + 0.01 * (1 - d), 0.01 - 0.01 * (1 - d)])


def test_reverse_optimization_and_back():
    # 3% + 2.5 x C w, with C w = (0.0264, 0.0076) from test_risk: 9.6% and 4.9%.
    cov, w = np.array([[0.04, 0.006], [0.006, 0.01]]), np.array([0.6, 0.4])
    mu = E.implied_returns(w, cov, 2.5, 0.03)
    assert mu == pytest.approx([0.096, 0.049])
    # The portfolio's own excess return over its variance gives the 2.5 back.
    assert E.implied_risk_aversion(w @ mu - 0.03, np.sqrt(w @ cov @ w)) == pytest.approx(2.5)
    # Optimizing on those returns gives the weights back.
    raw = np.linalg.solve(cov, mu - 0.03)
    assert raw / raw.sum() == pytest.approx(w)


def test_black_litterman_by_hand():
    # One asset: a prior of 5% and a view of 9%, both with variance 0.02, meet at 7%.
    assert E.black_litterman([0.05], [[0.04]], [[1]], [0.09], [0.02], tau=0.5) == pytest.approx([0.07])
    # A view with no confidence leaves the prior alone.
    assert E.black_litterman([0.05], [[0.04]], [[1]], [0.09], [1e9], tau=0.5) == pytest.approx([0.05])
    # A view on one asset moves a correlated one too: tau C = [[0.02, 0.01], [0.01, 0.02]], and half of the
    # 4-point surprise in the first carries over at 0.01 / 0.02.
    post = E.black_litterman([0.05, 0.05], [[0.04, 0.02], [0.02, 0.04]], [[1, 0]], [0.09], [0.02], tau=0.5)
    assert post == pytest.approx([0.07, 0.06])


def test_an_assumption_after_prices_move():
    # On track after a year, 7% stays 7%.
    assert E.remaining_return(0.07, 20, 1, 1.07) == pytest.approx(0.07)
    # Up 20% in the first of 20 years: 1.07^20 / 1.2 = 3.22474, to the power 1/19 is 1.063562.
    assert E.remaining_return(0.07, 20, 1, 1.20) == pytest.approx(0.0635621, abs=1e-6)
    assert E.remaining_return(0.07, 20, 1, 0.90) > 0.07
    with pytest.raises(ValueError):
        E.remaining_return(0.07, 5, 5, 1.0)


def test_building_blocks():
    # 2% dividends, 1% fewer shares, 2% inflation, 1.5% real growth and a P/E falling 0.5% a year: 6%.
    assert E.grinold_kroner(0.02, 0.02, 0.015, share_change=-0.01, valuation_change=-0.005) == pytest.approx(0.06)
    # 0.75 x 0.8 x 0.2 x 0.3 + 0.25 x 0.2 x 0.3 = 3.6% + 1.5%.
    assert E.singer_terhaar(0.20, 0.8, 0.3, 0.75) == pytest.approx(0.051)
