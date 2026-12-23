import numpy as np
import pandas as pd
import pytest

from asset_allocation.engine import on_schedule, simulate
from asset_allocation.market import ALL, CORE, Market, collapse, expand, mix_returns
from asset_allocation.pipeline import benchmark_run
from asset_allocation.returns import tbill_return

MIX = np.array([0.22, 0.22, 0.17, 0.17, 0.22])


def test_a_mix_drifts_inside_the_month_and_resets_at_its_end():
    dates = pd.to_datetime(["2026-01-29", "2026-01-30", "2026-02-02"])
    r = pd.DataFrame({"a": [0.10, 0.00, 0.10], "b": [0.00, 0.10, 0.00]}, index=dates)
    # Day 1: 0.5 x 1.10 + 0.5 x 1.00 = 1.05, up 5%.
    # Day 2: 0.5 x 1.10 + 0.5 x 1.10 = 1.10, up 1.10 / 1.05 - 1 = 4.7619%.
    # Day 3 starts a month at half and half again: up 5%.
    assert mix_returns(r, [0.5, 0.5]).tolist() == pytest.approx([0.05, 1.10 / 1.05 - 1, 0.05])


def test_class_weights_become_fund_weights_and_back():
    w = [0.49, 0.23, 0.05, 0.20, 0.03, 0.0]
    funds = expand(w, MIX)
    # Bonds: 23% x 22% in long Treasuries = 5.06%.
    assert funds[ALL.index("VT")] == 0.49 and funds[ALL.index("TLT")] == pytest.approx(0.0506)
    assert collapse(funds) == pytest.approx(w)
    split = np.full(10, 0.1)
    tilted = expand(w, MIX, split)
    assert tilted[0] == 0 and tilted[len(CORE) :].sum() == pytest.approx(0.49)
    assert collapse(tilted) == pytest.approx(w)


def small_market(days: int = 6, start: str = "2026-01-28") -> Market:
    """Every fund flat, on real trading days around a month end."""
    dates = pd.bdate_range(start, periods=days)
    return Market(pd.DataFrame(0.0, index=dates, columns=list(ALL)), pd.Series(0.036, index=dates), MIX)


def test_month_ends_are_the_last_trading_days():
    m = small_market()  # January 28, 29, 30 and February 2, 3, 4
    assert m.month_ends().tolist() == [2]
    # A record that stops on the last weekday of a month counts that day too.
    assert small_market(3).month_ends().tolist() == [2]


def test_cash_earns_the_bill_rate_for_the_days_held():
    m = small_market()
    # Friday January 30 to Monday February 2 is three days at the rate quoted on Friday.
    assert m.cash.iloc[3] == pytest.approx(tbill_return(0.036, 3))
    assert m.cash.iloc[1] == pytest.approx(tbill_return(0.036, 1))


def test_gaps_and_missing_funds_stop_the_run():
    dates = pd.bdate_range("2026-01-28", periods=3)
    funds = pd.DataFrame(0.0, index=dates, columns=list(ALL))
    holes = funds.copy()
    holes.loc[dates[1], "VT"] = np.nan
    with pytest.raises(ValueError, match="gaps"):
        Market(holes, pd.Series(0.03, index=dates), MIX)
    with pytest.raises(ValueError, match="no returns for GSG"):
        Market(funds.drop(columns="GSG"), pd.Series(0.03, index=dates), MIX)


def test_an_order_trades_at_the_next_close_and_pays_its_cost():
    returns = np.array([[0.0, 0.0], [0.10, 0.0], [0.0, 0.0]])
    dates = pd.bdate_range("2026-03-02", periods=3)
    run = simulate(returns, dates, 0, np.array([0.5, 0.5]), on_schedule({0: np.array([1.0, 0.0])}), cost=0.01)
    # Asked on day 0, traded at day 1's close. Day 1: 0.5 x 1.1 + 0.5 = 1.05.
    # Weights before the trade: 0.55 / 1.05 = 0.5238 and 0.4762.
    # Bought 0.4762 and sold 0.4762, so turnover is 0.9524 and the cost 0.9524%.
    turnover = 2 * (1 - 0.55 / 1.05)
    assert run.trades["turnover"].tolist() == pytest.approx([turnover])
    assert run.value.tolist() == pytest.approx([1.0, 1.05 * (1 - 0.01 * turnover), 1.05 * (1 - 0.01 * turnover)])
    assert run.weights[0].tolist() == [0.5, 0.5] and run.weights[1].tolist() == [1.0, 0.0]


def test_an_order_on_the_last_day_is_kept_but_not_traded():
    returns = np.zeros((2, 2))
    run = simulate(
        returns,
        pd.bdate_range("2026-03-02", periods=2),
        0,
        np.array([0.5, 0.5]),
        on_schedule({1: np.array([1.0, 0.0])}),
        cost=0.01,
    )
    assert run.trades.empty and run.order.tolist() == [1.0, 0.0] and run.value.iloc[-1] == 1.0


def test_the_benchmark_resets_at_month_end_for_free():
    m = small_market()
    m.funds.loc[m.dates[1], "VT"] = 0.10
    weights = np.zeros(len(ALL))
    weights[0], weights[ALL.index("BIL")] = 0.5, 0.5
    run = benchmark_run(m, 0, weights)
    # Up 5% on day 1; the drifted weight 0.55 / 1.05 goes back to one half on January 30.
    assert run.value.tolist() == pytest.approx([1.0, 1.05, 1.05, 1.05, 1.05, 1.05])
    assert run.weights[1][0] == pytest.approx(0.55 / 1.05) and run.weights[2][0] == 0.5
