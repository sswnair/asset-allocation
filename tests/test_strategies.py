import numpy as np
import pandas as pd
import pytest

from asset_allocation import policy, rebalance
from asset_allocation.dynamic import Insurance, Ladder, ewma_covariances
from asset_allocation.engine import on_schedule, simulate
from asset_allocation.inputs import History
from asset_allocation.leader import follow, trailing_sharpe
from asset_allocation.market import collapse, expand
from asset_allocation.sectors import SECTORS, market_split, sector_split, tilt
from asset_allocation.strategic import reshape
from asset_allocation.tactical import scores, tilts, trend


@pytest.fixture(scope="module")
def strategies(data_folder):
    return policy.policies(data_folder, "2026-12-22")


@pytest.fixture(scope="module")
def mix(data_folder):
    return policy.bond_mix(data_folder, "2026-12-22")


@pytest.fixture(scope="module")
def history(loaded):
    return History(loaded[0].market)


# -- tactical ----------------------------------------------------------------


def test_scores_are_standard_and_capped():
    # Mean 2, sample deviation 1: scores -1, 0, 1.
    assert scores([1.0, 2.0, 3.0]).tolist() == pytest.approx([-1.0, 0.0, 1.0])
    # Eleven zeros and a twelve: mean 1, deviation sqrt(132 / 11) = 3.4641, so (12 - 1) / 3.4641 = 3.18, capped at 2.
    assert scores([0.0] * 11 + [12.0])[-1] == 2.0
    assert scores([0.3, 0.3, 0.3]).tolist() == [0.0, 0.0, 0.0]


def test_growth_skips_the_latest_days(history):
    day = 3000
    x = history.classes
    # Four days back, skipping the last one: the returns of days t - 3, t - 2 and t - 1.
    assert history.growth(day, 4, 1) == pytest.approx(np.prod(1 + x[day - 3 : day], axis=0) - 1)


def test_tilts_stay_inside_the_trusts_limits(history, strategies):
    p = strategies[1]
    for day in (1000, 2500, 4600):
        t = tilts(history, history.at(day, p.target), p)
        assert t.weights.sum() == pytest.approx(1.0)
        assert not p.breaches(t.weights).any()


def test_equal_momentum_leaves_the_views_at_the_implied_returns(history, strategies, monkeypatch):
    from asset_allocation import tactical

    monkeypatch.setattr(tactical, "momentum", lambda h, day: np.zeros(5))
    t = tilts(history, history.at(2000, strategies[1].target), strategies[1])
    assert t.view == pytest.approx(t.implied) and t.blended == pytest.approx(t.implied)


def test_trend_sells_what_is_below_its_ten_month_average(history, strategies, loaded):
    ends = loaded[0].market.month_ends()
    day = int(ends[100])
    gap, w = trend(history, day, ends, strategies[1])
    values = np.exp(history.logs[ends[91:101] + 1][:, :5])  # the last ten month ends
    assert gap == pytest.approx(values[-1] / values.mean(axis=0) - 1)
    out = gap <= 0
    assert (w[:5][out] == 0).all() and w[:5][~out] == pytest.approx(strategies[1].target[:5][~out])
    assert w.sum() == pytest.approx(1.0)


# -- sectors -----------------------------------------------------------------


def test_a_tilt_moves_half_the_limit_per_point_of_score():
    # Limit 5 points: a score of 2 adds 5, a score of -2 takes 5, and they cancel.
    assert tilt([0.5, 0.3, 0.2], [2.0, 0.0, -2.0], 0.05) == pytest.approx([0.55, 0.30, 0.15])
    assert tilt([0.5, 0.3, 0.2], [0.0, 0.0, 0.0], 0.05) == pytest.approx([0.5, 0.3, 0.2])


def test_what_a_small_sector_cannot_give_is_spread_over_the_rest():
    # The third sector can only lose its 2 points. The wish is 0.65, 0.38 and 0.00 (from -0.03), 3 points too many.
    # The first is capped at 0.65, so it gives up 1.5 and the second 1.5: 0.635 + 0.365 + 0.
    assert tilt([0.60, 0.38, 0.02], [2.0, 0.0, -2.0], 0.05) == pytest.approx([0.635, 0.365, 0.0])


def test_sector_weights_are_the_latest_known(loaded):
    table = loaded[0].sectors
    w = market_split(table, pd.Timestamp("2020-02-10"))
    row = table.loc["2020-01-31", list(SECTORS)]
    assert w == pytest.approx((row / row.sum()).to_numpy())
    with pytest.raises(ValueError, match="no sector weights"):
        market_split(table, pd.Timestamp("2011-01-01"))


def test_no_sector_split_before_the_first_weights(loaded):
    market, table = loaded[0].market, loaded[0].sectors
    before = int(np.searchsorted(market.dates, table.index[0])) - 1
    assert sector_split(market, table, before) is None
    base, score, tilted = sector_split(market, table, before + 1)
    assert np.abs(tilted - base).max() <= 0.05 + 1e-9 and tilted.sum() == pytest.approx(1.0)
    assert np.sign(tilted - base)[np.argmax(score)] == 1


# -- dynamic -----------------------------------------------------------------


def test_ewma_covariance_by_hand():
    # One asset, first estimate 0.0001 from one day, then 0.97 x 0.0001 + 0.03 x 0.0004 = 0.000109, times 252.
    s = ewma_covariances(np.array([[0.01], [0.02]]), decay=0.97, start=1)
    assert s[1, 0, 0] == pytest.approx(0.000109 * 252)


def test_the_ladder_steps_down_as_volatility_rises(strategies, mix):
    target = 0.1242
    calm, rough = np.diag([0.15, 0.07, 0.05, 0.17, 0.2, 0.001]) ** 2, np.diag([0.60, 0.25, 0.15, 0.7, 0.5, 0.001]) ** 2
    ladder = Ladder(np.array([calm, rough]), strategies, target, mix)
    assert ladder.position(0) == 0.0 and ladder.weights(0) == pytest.approx(strategies[1].target)
    down = ladder.position(1)
    assert down > 0 and ladder.volatility(ladder.at(down), 1) <= target < ladder.volatility(ladder.at(down - 0.05), 1)
    # Halfway between Strategies 1 and 2: equities 0.5 x 49% + 0.5 x 34% = 41.5%.
    assert ladder.at(0.5)[0] == pytest.approx(0.415)
    assert ladder.at(3.0).tolist() == [0, 0, 0, 0, 0, 1]


def test_the_ladder_waits_until_a_class_leaves_its_range(strategies, mix):
    ladder = Ladder(np.array([np.eye(6) * 1e-6]), strategies, 0.1242, mix)
    near, far = strategies[1].target.copy(), strategies[1].target.copy()
    near[0], near[1] = 0.53, 0.19  # 4 points away
    far[0], far[1] = 0.55, 0.17  # 6 points away
    assert ladder.plan(0, expand(near, mix), 1.0) is None
    assert collapse(ladder.plan(0, expand(far, mix), 1.0)) == pytest.approx(strategies[1].target)


def test_insurance_exposure_by_hand(strategies, mix):
    i = Insurance(strategies[1], mix)
    # At the peak: 5 x (1 - 0.8) / 1 = 100%.
    assert i.exposure(1.0, 1.0) == pytest.approx(1.0)
    # 10% below it: 5 x (0.9 - 0.8) / 0.9 = 55.6%, so bills hold 44.4%.
    assert i.exposure(0.9, 1.0) == pytest.approx(5 * 0.1 / 0.9)
    assert i.weights(0.5)[0] == pytest.approx(0.245) and i.weights(0.5)[5] == pytest.approx(0.5)
    assert i.exposure(0.8, 1.0) == 0.0 and i.exposure(0.7, 1.0) == 0.0


def test_the_floor_rises_with_the_portfolio(strategies, mix):
    i = Insurance(strategies[1], mix)
    full = expand(strategies[1].target, mix)
    assert i.plan(0, full, 2.0) is None and i.peak == 2.0
    # From a peak of 2 the floor is 1.6. At 1.8 the exposure is 5 x 0.2 / 1.8 = 55.6%.
    assert collapse(i.plan(1, full, 1.8))[5] == pytest.approx(1 - 1 / 1.8)


# -- rebalancing -------------------------------------------------------------


def drifted(strategies, mix, equities):
    w = strategies[1].target.copy()
    w[1] -= equities - w[0]
    w[0] = equities
    return expand(w, mix)


def test_range_rule_trades_only_outside_the_range(strategies, mix):
    p = strategies[1]
    plan, half, back = (
        rebalance.by_range(p, mix),
        rebalance.by_range(p, mix, share=0.5),
        rebalance.by_range(p, mix, halfway=True),
    )
    assert plan(0, drifted(strategies, mix, 0.535), 1.0) is None
    assert collapse(plan(0, drifted(strategies, mix, 0.545), 1.0)) == pytest.approx(p.target)
    assert collapse(half(0, drifted(strategies, mix, 0.52), 1.0)) == pytest.approx(p.target)
    # Halfway from 55% to 49% is 52%.
    assert collapse(back(0, drifted(strategies, mix, 0.55), 1.0))[0] == pytest.approx(0.52)


def test_norways_rule_needs_two_points_and_a_month_end(strategies, mix):
    plan = rebalance.norway(strategies[1], mix, {5})
    assert plan(4, drifted(strategies, mix, 0.55), 1.0) is None
    assert plan(5, drifted(strategies, mix, 0.505), 1.0) is None
    assert collapse(plan(5, drifted(strategies, mix, 0.515), 1.0))[0] == pytest.approx(0.49)


def test_calendar_rules():
    targets, ends = np.array([1.0]), np.array([3, 25, 46, 67, 88])
    assert rebalance.spacing(ends, 20, 2) == {25, 67}
    plan = rebalance.calendar(targets, {25})
    assert plan(25, None, 1.0) is targets and plan(26, None, 1.0) is None
    assert rebalance.never()(25, None, 1.0) is None


def test_corridor_by_hand():
    # Variance against the rest: 0.2^2 + 0.1^2 - 2 x 0.5 x 0.2 x 0.1 = 0.03.
    # 4 x 0.001 / (4 x 0.03) = 3.33 points.
    assert rebalance.corridor(0.5, 0.2, 0.1, 0.5, 0.001, 4.0) == pytest.approx(0.004 / 0.12)
    # Wider with a higher cost or correlation, narrower with more volatility.
    assert rebalance.corridor(0.5, 0.2, 0.1, 0.5, 0.002, 4.0) > rebalance.corridor(0.5, 0.2, 0.1, 0.5, 0.001, 4.0)
    assert rebalance.corridor(0.5, 0.2, 0.1, 0.8, 0.001, 4.0) > rebalance.corridor(0.5, 0.2, 0.1, 0.5, 0.001, 4.0)
    assert rebalance.corridor(0.5, 0.3, 0.1, 0.5, 0.001, 4.0) < rebalance.corridor(0.5, 0.2, 0.1, 0.5, 0.001, 4.0)
    assert rebalance.corridor(0.03, 0.05, 0.1, 0.9, 0.001, 4.0) == 0.03


# -- scenarios and the Leader ------------------------------------------------


def test_reshaped_months_have_the_mean_and_volatility_asked_for():
    x = reshape(np.array([[0.01, 0.0], [0.03, 0.02], [-0.01, 0.07]]), [0.005, 0.002], [0.04, 0.02])
    assert x.mean(axis=0) == pytest.approx([0.005, 0.002]) and x.std(axis=0, ddof=1) == pytest.approx([0.04, 0.02])


def test_trailing_sharpe_by_hand():
    r = np.array([[0.0], [0.01], [0.03]])
    # Mean 0.02, deviation 0.0141421: 1.41421 x sqrt(252) = 22.4499.
    assert trailing_sharpe(r, np.zeros(3), 2, 100)[0] == pytest.approx(np.sqrt(2) * np.sqrt(252))


def test_the_leader_switches_at_the_next_close_and_pays_for_it(monkeypatch):
    from asset_allocation import leader

    monkeypatch.setattr(leader, "MINIMUM", 2)
    dates = pd.bdate_range("2026-03-02", periods=5)
    returns = np.array([[0.0, 0.0], [0.01, 0.0], [0.02, 0.001], [0.01, 0.0], [0.01, 0.0]])
    a = simulate(returns, dates, 0, np.array([1.0, 0.0]), on_schedule({}), 0.0)
    b = simulate(returns, dates, 0, np.array([0.0, 1.0]), on_schedule({}), 0.0)
    found = follow({"steady": b, "strong": a}, np.zeros(5), np.array([2]), "steady", cost=0.01)
    # Through day 2 it holds "steady". Strong has the better ratio on day 2, 1.5% / 0.707% against 0.05% / 0.0707%.
    # The switch happens at day 3's close: sell 1 and buy 1, a turnover of 2 and a cost of 2%.
    assert found.chosen.tolist() == ["strong"] and found.today == "strong"
    assert found.run.value.tolist() == pytest.approx([1.0, 1.0, 1.001, 1.001 * 0.98, 1.001 * 0.98 * 1.01])
    assert found.run.weights[2].tolist() == [0.0, 1.0] and found.run.weights[3].tolist() == [1.0, 0.0]
