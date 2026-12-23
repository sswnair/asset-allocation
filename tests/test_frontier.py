import numpy as np
import pytest

from asset_allocation import frontier as F
from asset_allocation.risk import historical_cvar, risk_contribution

# Two assets that don't move together: 10% and 6% expected, 20% and 10% volatility.
MU, COV = np.array([0.10, 0.06]), np.diag([0.04, 0.01])


def two(low=(0, 0), high=(1, 1)):
    return F.Frontier(MU, COV, low, high)


def test_two_assets_by_hand():
    f = two()
    # Lowest risk: 0.01 / (0.04 + 0.01) = 20% in the first.
    assert f.lowest_risk() == pytest.approx([0.2, 0.8])
    assert f.highest_return() == pytest.approx([1, 0])
    # Best Sharpe ratio over 2%: 0.08 / 0.04 = 2 against 0.04 / 0.01 = 4, so a third and two thirds.
    assert f.best_sharpe(0.02) == pytest.approx([1 / 3, 2 / 3])
    # Risk aversion 4: 20% + (1 / 4) x (0.10 - 0.06) / 0.05 = 40%.
    assert f.best_utility(4) == pytest.approx([0.4, 0.6])
    assert f.best_utility(0) == pytest.approx([1, 0])
    # 8% needs half of each. Its volatility is sqrt(0.25 x 0.04 + 0.25 x 0.01) = 11.18%.
    assert f.for_return(0.08) == pytest.approx([0.5, 0.5])
    assert f.for_risk(np.sqrt(0.0125)) == pytest.approx([0.5, 0.5])


def test_limits_bind():
    f = two(high=(0.3, 1))
    assert f.best_utility(4) == pytest.approx([0.3, 0.7])
    assert f.highest_return() == pytest.approx([0.3, 0.7])
    assert two(low=(0.25, 0)).lowest_risk() == pytest.approx([0.25, 0.75])


def test_goals_out_of_reach_give_the_closest_mix():
    f = two()
    assert f.for_return(0.50) == pytest.approx([1, 0])
    assert f.for_return(0.01) == pytest.approx([0.2, 0.8])
    assert f.for_risk(0.01) == pytest.approx([0.2, 0.8])
    assert f.for_risk(0.90) == pytest.approx([1, 0])
    # Nothing beats bills at 12%, so the lowest risk mix.
    assert f.best_sharpe(0.12) == pytest.approx([0.2, 0.8])
    assert f.best_treynor([1, 1], 0.12) == pytest.approx([0.2, 0.8])


def test_limits_that_cannot_be_met_are_refused():
    with pytest.raises(ValueError):
        two(low=(0.6, 0.6))
    with pytest.raises(ValueError):
        two(high=(0.4, 0.4))
    with pytest.raises(ValueError):
        two(low=(0.5, 0), high=(0.4, 1))


def test_best_treynor_is_a_corner():
    # Excess returns of 8% and 4% on betas of 1.6 and 0.5: 0.05 against 0.08, so as much of the second as allowed.
    assert two(high=(1, 0.7)).best_treynor([1.6, 0.5], 0.02) == pytest.approx([0.3, 0.7])


def test_no_mix_on_a_fine_grid_does_better():
    mu = np.array([0.08, 0.05, 0.03])
    cov = np.array([[0.04, 0.004, 0.0], [0.004, 0.01, 0.002], [0.0, 0.002, 0.0036]])
    low, high = np.array([0.1, 0.0, 0.05]), np.array([0.7, 0.6, 0.5])
    f = F.Frontier(mu, cov, low, high)
    steps = np.arange(0, 1.0001, 0.01)
    grid = np.array([(x, y, 1 - x - y) for x in steps for y in steps])
    grid = grid[((grid >= low - 1e-9) & (grid <= high + 1e-9)).all(axis=1)]
    vol, ret = np.sqrt(np.einsum("ij,jk,ik->i", grid, cov, grid)), grid @ mu
    assert f.sigma(f.lowest_risk()) <= vol.min() + 1e-12
    w = f.best_sharpe(0.02)
    assert (w @ mu - 0.02) / f.sigma(w) >= ((ret - 0.02) / vol).max() - 1e-12
    w = f.for_risk(0.10)
    assert f.sigma(w) <= 0.10 + 1e-9 and w @ mu >= ret[vol <= 0.10].max() - 1e-12
    w = f.for_return(0.06)
    assert w @ mu >= 0.06 - 1e-9 and f.sigma(w) <= vol[ret >= 0.06].min() + 1e-12


def test_the_curve_climbs():
    f = two()
    mixes = f.curve(20)
    assert np.allclose(mixes.sum(axis=1), 1)
    assert (np.diff(mixes @ MU) > 0).all()
    assert (np.diff([f.sigma(w) for w in mixes]) > 0).all()


def test_risk_parity():
    # Uncorrelated assets: weights in proportion to 1 / volatility, 5 and 10.
    assert F.risk_parity(COV) == pytest.approx([1 / 3, 2 / 3])
    cov = np.array([[0.04, 0.006, 0.01], [0.006, 0.01, 0.0], [0.01, 0.0, 0.0225]])
    parts = risk_contribution(F.risk_parity(cov), cov)
    assert parts == pytest.approx(np.full(3, parts.sum() / 3))


def test_lowest_cvar():
    # One bad month in ten. The first asset loses 20% in it, the second gains 5%, and otherwise 2% and 0%.
    x = np.array([[-0.20, 0.05]] + [[0.02, 0.0]] * 9)
    # At 90% the measure is the single worst month. The losses are equal in both kinds of month when
    # -0.20 w + 0.05 (1 - w) = 0.02 w, so w = 5/27.
    w = F.lowest_cvar(x, [0, 0], [1, 1], confidence=0.90)
    assert w == pytest.approx([5 / 27, 22 / 27], abs=1e-6)
    assert historical_cvar(x @ w, 0.90) == pytest.approx(-0.02 * 5 / 27, abs=1e-7)


def test_best_sortino_beats_a_grid():
    rng = np.random.default_rng(5)
    e = rng.standard_t(4, size=(240, 3)) * [0.04, 0.02, 0.03] + [0.006, 0.002, 0.003]

    def ratio(w):
        r = e @ w
        return r.mean() / np.sqrt(np.mean(np.minimum(r, 0) ** 2))

    w = F.best_sortino(e, np.zeros(3), np.ones(3), np.full(3, 1 / 3))
    assert w.sum() == pytest.approx(1)
    assert all(ratio(w) >= ratio(v) - 1e-9 for v in rng.dirichlet(np.ones(3), 2000))
    # With every mean below zero, the smallest downside deviation instead.
    calm = F.best_sortino(e - 0.05, np.zeros(3), np.ones(3), np.full(3, 1 / 3))
    short = np.minimum((e - 0.05) @ calm, 0)
    assert all(
        np.mean(short**2) <= np.mean(np.minimum((e - 0.05) @ v, 0) ** 2) + 1e-12 for v in rng.dirichlet(np.ones(3), 500)
    )


def test_resampling_spreads_the_weights():
    w = F.resampled(MU, COV, [0, 0], [1, 1], 0.02, years=20, draws=100)
    assert w.sum() == pytest.approx(1) and (w > 0).all()
    assert w == pytest.approx(F.resampled(MU, COV, [0, 0], [1, 1], 0.02, years=20, draws=100))  # same seed, same answer
