import numpy as np
import pytest

from asset_allocation import returns as R


def test_holding_period_return_splits_into_price_and_income():
    # Bought at 100, sold at 105, 2 of dividends: (105 - 100 + 2) / 100 = 7%, of which 5% is price and 2% income.
    assert R.holding_period_return(100, 105, 2) == pytest.approx(0.07)
    assert R.price_and_income_return(100, 105, 2) == pytest.approx((0.05, 0.02))
    with pytest.raises(ValueError):
        R.holding_period_return(0, 105)


def test_the_three_means():
    # +10% then -10%: the average is 0, but 1.1 x 0.9 = 0.99, so wealth shrinks sqrt(0.99) - 1 = -0.501% a period.
    assert R.arithmetic_mean([0.10, -0.10]) == pytest.approx(0.0)
    assert R.geometric_mean([0.10, -0.10]) == pytest.approx(-0.00501256, abs=1e-8)
    # The same amount invested at prices of 10 and 20 buys at 2 / (1/10 + 1/20) = 13.33 on average, not 15.
    assert R.harmonic_mean([10, 20]) == pytest.approx(40 / 3)
    assert R.geometric_mean([0.5, -1.0]) == -1.0
    with pytest.raises(ValueError):
        R.geometric_mean([])
    with pytest.raises(ValueError):
        R.harmonic_mean([1, 0])


def test_linking_and_annualizing():
    # 1.1 x 1.1 - 1 = 21% over two years is 10% a year. Half a year is left as it is.
    assert R.total_return([0.1, 0.1]) == pytest.approx(0.21)
    assert R.annualize(0.21, 2) == pytest.approx(0.10)
    assert R.annualize(0.03, 0.5) == 0.03


def test_other_return_measures():
    assert R.continuously_compounded(0.05) == pytest.approx(0.04879016)
    # 5% with 2% inflation: 1.05 / 1.02 - 1 = 2.941%.
    assert R.real_return(0.05, 0.02) == pytest.approx(0.02941176)
    # A 10% return, half as much borrowed as owned at 4%: 10% + 0.5 x (10% - 4%) = 13%.
    assert R.leveraged_return(0.10, 0.04, 0.5) == pytest.approx(0.13)
    # Taxed at 25%: 8% becomes 6%, and 12% volatility becomes 9%.
    assert R.after_tax_return(0.08, 0.25) == pytest.approx(0.06)
    assert R.after_tax_volatility(0.12, 0.25) == pytest.approx(0.09)


def test_time_weighted_return_ignores_the_deposit():
    # 100 grows to 120 (+20%). 80 is added, and 200 falls to 180 (-10%). 1.2 x 0.9 - 1 = 8%.
    assert R.time_weighted_return([100, 120, 180], [0, 80, 0]) == pytest.approx(0.08)
    with pytest.raises(ValueError):
        R.time_weighted_return([100], [0])


def test_money_weighted_return_counts_the_deposit():
    # 100 now and 100 in a year become 220 in two: 100x^2 + 100x = 220, x = (-1 + sqrt(9.8)) / 2 = 1.06525.
    assert R.money_weighted_return([-100, -100, 220], [0, 1, 2]) == pytest.approx(0.0652476, abs=1e-7)
    with pytest.raises(ValueError):
        R.money_weighted_return([100, 100], [0, 1])


def test_treasury_bill_yields():
    # A 90-day bill at a 4% discount costs 1 - 0.04 x 90/360 = 0.99 and earns 0.01 / 0.99 = 1.0101%.
    price = R.tbill_price(0.04, 90)
    assert price == pytest.approx(0.99)
    assert R.holding_period_yield(price) == pytest.approx(0.01010101)
    assert R.money_market_yield(price, 90) == pytest.approx(0.04040404)  # x 360/90
    assert R.bond_equivalent_yield(price, 90) == pytest.approx(0.04096521)  # x 365/90
    assert R.effective_annual_yield(price, 90) == pytest.approx(0.0416017, abs=1e-6)  # 1.010101^(365/90) - 1
    # Held for its whole 91 days, a bill earns its holding period yield: 1 / (1 - 0.04 x 91/360) - 1.
    assert R.tbill_return(0.04, 91) == pytest.approx(1 / (1 - 0.04 * 91 / 360) - 1)
    assert R.tbill_return(0.04, 0) == pytest.approx(0.0)


def test_geometric_mean_is_near_the_average_less_half_the_variance():
    r = np.array([0.03, -0.02, 0.01, 0.02, -0.01, 0.015])
    assert R.geometric_mean(r) == pytest.approx(r.mean() - r.var() / 2, abs=2e-6)
