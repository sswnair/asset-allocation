import numpy as np
import pandas as pd
import pytest

from asset_allocation import analysis
from asset_allocation.policy import CLASSES


def test_falls_run_from_a_high_to_the_low_before_the_next_high():
    dates = pd.bdate_range("2026-03-02", periods=7)
    # Value: 1.00, 1.10, 0.99, 0.88, 1.21, 1.089, 1.30. Falls: 1.10 to 0.88 is 20%, 1.21 to 1.089 is 10%.
    value = np.array([1.00, 1.10, 0.99, 0.88, 1.21, 1.089, 1.30])
    returns = pd.Series(np.concatenate([[0.0], value[1:] / value[:-1] - 1]), index=dates)
    f = analysis.falls(returns, 2)
    assert f["loss"].tolist() == pytest.approx([-0.20, -0.10])
    assert f["start"].tolist() == [dates[1], dates[4]] and f["end"].tolist() == [dates[3], dates[5]]


def test_the_funds_track_the_trusts_published_benchmark(loaded, data_folder):
    check = analysis.fund_check(data_folder, loaded[0])
    assert len(check) == 32
    trust = check[check["what"].str.startswith("Strategy")]
    assert trust["gap"].abs().max() < 0.0035
    # Strategy 1 over ten years to November 30, 2026: CalPERS shows 7.86% for the benchmark.
    row = trust[(trust["what"] == "Strategy 1") & (trust["years"] == 10)].iloc[0]
    assert row["published"] == 0.0786 and row["funds"] == pytest.approx(0.0802, abs=0.0002)


def test_periods_the_funds_do_not_cover_are_left_out(recent, data_folder):
    check = analysis.fund_check(data_folder, recent.data)
    assert check["years"].max() == 5


def test_the_rebuilt_study_matches_calpers_volatilities(data_folder):
    s = analysis.study_check(data_folder)
    assert len(s) == 11 and (s["volatility"] - s["published_volatility"]).abs().max() < 0.001
    assert (s["return"] - s["published_return"]).abs().max() < 0.002


def test_drift_moves_the_published_holdings_with_prices(results, data_folder):
    d = analysis.drift(results, data_folder)
    # Equities were 13,062.2 of 26,348.8: 49.57%.
    assert d.loc["Equities", "published"] == pytest.approx(13062.2 / 26348.8)
    grown = d["published"] * (1 + d["return"])
    assert d["today"].tolist() == pytest.approx((grown / grown.sum()).tolist())
    assert d["breach"].tolist() == ((d["today"] < d["low"]) | (d["today"] > d["high"])).tolist()


def test_the_past_sell_offs_lose_less_with_less_in_equities(results):
    s = analysis.stress(results, ["cerbt1", "long_return", "long_risk"])
    assert len(s) == 6 and s["loss"].min() < -0.45  # 2008 to 2009
    assert (s["long_return"] < s["cerbt1"]).all() and (s["cerbt1"] < s["long_risk"]).all()


def test_the_benchmark_is_the_best_mix_for_its_implied_returns(results, loaded):
    e = analysis.expected(results, loaded[1])
    board, w = results.data.board, results.data.policies[1].target
    implied = e["implied"].to_numpy() + board.volatility**2 / 2  # back to averages
    # Reverse optimization: excess return over marginal risk is the same for every class held.
    ratio = (implied[:5] - implied[5]) / (board.cov @ w)[:5]
    assert ratio == pytest.approx(np.full(5, e.attrs["risk_aversion"]))


def test_a_trade_rule_that_never_trades_drifts_furthest(results):
    t = analysis.rebalancing(results)
    assert t.loc["Never", "trades"] == 0 and t.loc["Never", "farthest"] == t["farthest"].max()
    assert t.loc["Every day", "cost"] == t["cost"].max()
    assert t.loc["At half the trust's limits", "trades"] > t.loc["At the trust's limits", "trades"]
    # Outside the range by the close, back inside by the next one.
    assert t.loc["At the trust's limits", "farthest"] < 0.08


def test_savers_pay_the_harmonic_mean(results):
    s = analysis.savers(results, ["cerbt1"]).loc["cerbt1"]
    path = np.concatenate([[1.0], np.cumprod(1 + results.monthly["cerbt1"].to_numpy())])
    assert s["average_cost"] == pytest.approx(1 / np.mean(1 / path[:-1]) / path[-1])
    assert s["worth"] == pytest.approx(1 / s["average_cost"])


def test_goals_far_away_can_carry_more_risk(answers):
    best, floor = answers.goals["best"], answers.goals["return"]
    assert (floor.diff(axis=1).iloc[:, 1:] > 0).all().all()  # a longer horizon raises the floor
    assert (floor.diff(axis=0).iloc[1:] < 0).all().all()  # more certainty lowers it
    assert best.loc[0.99, 1] == "bills"


def test_a_run_as_of_an_earlier_day_matches_the_later_one(recent, answers):
    before = answers.before
    n = len(before.record)
    for k, a in before.approaches.items():
        if a.kind != "Long-term":
            assert np.abs(a.run.value.to_numpy() - recent.approaches[k].run.value.to_numpy()[:n]).max() < 1e-10, k


def test_the_inside_of_a_mix_adds_up(answers, recent):
    w = recent.data.policies[1].target
    assert answers.look["bonds"].sum() == pytest.approx(w[1])
    assert answers.look["sectors"].sum() == pytest.approx(w[0], abs=1e-5) and answers.look[
        "regions"
    ].sum() == pytest.approx(w[0], abs=1e-5)


def test_style_analysis_finds_strategy_1_from_its_returns(results):
    s = analysis.style(results, "cerbt1")
    assert s["style"].tolist() == pytest.approx(results.data.policies[1].target.tolist(), abs=0.01)


def test_value_at_risk_methods_agree_where_they_should(results):
    v = analysis.value_at_risk(results)
    assert v["monte_carlo"].tolist() == pytest.approx(v["parametric"].tolist(), rel=0.02)
    assert (v["parametric_cvar"] > v["parametric"]).all() and (v["historical_cvar"] > v["historical"]).all()
    check = analysis.var_check(results)
    assert 0.03 < check["share"] < 0.07 and check["days"] == results.last - results.first


def test_expected_figures_are_for_the_weights_given(results):
    o = analysis.prospect(results, np.eye(6)[5])
    board = results.data.board
    # Bills only: the expected return is the bills', and the volatility the board gives them.
    assert (
        o.compound == pytest.approx(results.outlook[20][5])
        and o.sigma == pytest.approx(board.volatility[5])
        and list(CLASSES)[5] == "Cash"
    )


def test_bill_yields_follow_the_quoting_conventions(results):
    y = analysis.bill_yields(results)
    # 4.34% for 91 days: price 1 - 0.0434 x 91 / 360 = 0.989029, so the yield to maturity is 1.1092%.
    assert y["discount"] == pytest.approx(0.0434) and y["holding_period"] == pytest.approx(0.011092, abs=1e-6)
    assert y["money_market"] == pytest.approx(0.011092 * 360 / 91, abs=1e-5) and y["bond_equivalent"] == pytest.approx(
        0.011092 * 365 / 91, abs=1e-5
    )
    assert y["effective"] == pytest.approx(1.011092 ** (365 / 91) - 1, abs=1e-5)


def test_the_frontier_is_never_below_strategy_1_at_the_same_risk(results):
    k = analysis.same_risk(results)
    assert k["frontier"] >= k["own"] and k["line"] > k["frontier"]
    assert k["weights"].sum() == pytest.approx(1.0)


def test_the_age_rule_falls_ten_points_a_decade(results):
    t = analysis.by_age(results)
    assert t["equities"].tolist() == pytest.approx([0.9, 0.8, 0.7, 0.6, 0.5])
    assert t["aversion"].dropna().is_monotonic_increasing


def test_doubling_needs_less_a_year_with_more_time(results):
    t = analysis.doubling(results, ["cerbt1", "long_risk"])
    # 2^(1/10) - 1 = 7.177%.
    assert t.loc[10, "needed"] == pytest.approx(0.07177, abs=1e-5)
    assert (t["cerbt1"].diff().dropna() > 0).all() and (t["long_risk"].diff().dropna() > 0).all()


def test_the_tilts_change_value_at_risk_by_the_difference(results):
    v = analysis.var_of_the_tilts(results)
    assert v["relative"] > 0 and abs(v["incremental"]) < v["relative"] < v["before"]


def test_value_added_uses_last_months_weights_and_returns(results):
    m = analysis.last_month(results)
    assert str(m["month"]) == "2026-11" and m["active"].sum() == pytest.approx(0.0)
    # Decided on October 30, traded at the close of November 2, so the returns start on November 3.
    classes = results.data.market.classes
    held = classes[(classes.index > "2026-11-02") & (classes.index <= "2026-11-30")]
    assert m["returns"].tolist() == pytest.approx(((1 + held).prod() - 1).tolist())
    assert m["value"] == pytest.approx(sum(a * r for a, r in zip(m["active"], m["returns"])))


def test_factors_and_the_specific_part_add_up_to_the_month(results):
    t = analysis.month_by_factor(results, ["cerbt1", "leader"])
    for k in t.index:
        assert t.loc[k].drop("return").sum() == pytest.approx(t.loc[k, "return"])
        assert t.loc[k, "return"] == pytest.approx(results.monthly[k].iloc[-1])


def test_a_saver_and_a_lump_sum_have_the_same_time_weighted_return(results):
    s = analysis.savers(results, ["cerbt1", "trend"])
    assert s["time_weighted"].tolist() == pytest.approx(s["lump_sum"].tolist())
    assert (s["monthly"] - s["lump_sum"]).abs().min() > 1e-4


def test_one_record_stated_many_ways(results, loaded):
    w = analysis.many_ways(results, loaded[1]["dividends"])
    assert 1 + w["holding_period"] == pytest.approx((1 + w["annualized"]) ** (185 / 12))
    assert (
        w["continuous"] == pytest.approx(np.log(1 + w["annualized"])) and w["geometric_month"] < w["arithmetic_month"]
    )
    assert 0 < w["world_income"] < 0.03


def test_the_two_brinson_models_share_a_total(results):
    b = analysis.brinson_year(results, "leader", 2025)
    assert b["bhb"].sum() == pytest.approx(b["bf"].sum())
    # Holding more of a class that rose less than the benchmark is a gain in one model and a loss in the other.
    assert b["bhb"][1] < 0 < b["bf"][1]


def test_combined_sharpe_by_hand(results):
    w = analysis.with_active(results, "sectors")
    assert w["combined"] == pytest.approx(np.hypot(w["benchmark"], w["information_ratio"]))
