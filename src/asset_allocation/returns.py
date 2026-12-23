"""Return measures.

Returns are decimals, so 0.05 is 5%. Unless a function says otherwise, a
return covers one period and the caller keeps the periods equal. The "CFA"
notes give the level and topic of the CFA Program curriculum where the
formula is taught.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def holding_period_return(begin: float, end: float, income: float = 0.0) -> float:
    """HPR = (end value - begin value + income) / begin value.

    CFA: Level I, Quantitative Methods."""
    if begin <= 0:
        raise ValueError("the begin value must be positive")
    return (end - begin + income) / begin


def price_and_income_return(begin: float, end: float, income: float) -> tuple[float, float]:
    """Splits the holding period return into (end - begin) / begin, the
    capital gain yield, and income / begin, the income yield."""
    if begin <= 0:
        raise ValueError("the begin value must be positive")
    return (end - begin) / begin, income / begin


def arithmetic_mean(returns) -> float:
    """The sum of the returns divided by their number: the best guess for one
    period. CFA: Level I, Quantitative Methods."""
    return float(np.mean(np.asarray(returns, dtype=float)))


def geometric_mean(returns) -> float:
    """[(1 + r1)(1 + r2)...(1 + rn)]^(1/n) - 1: the constant return that ends
    at the same wealth. It is never above the arithmetic mean, and for small
    returns the gap is close to half the variance. CFA: Level I,
    Quantitative Methods."""
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        raise ValueError("no returns")
    if (r <= -1).any():
        return -1.0
    return float(np.expm1(np.mean(np.log1p(r))))


def harmonic_mean(values) -> float:
    """n / (1/x1 + ... + 1/xn). With prices, it is the average price paid by
    someone who invests the same amount each time. CFA: Level I,
    Quantitative Methods."""
    x = np.asarray(values, dtype=float)
    if (x <= 0).any():
        raise ValueError("the harmonic mean needs positive values")
    return float(x.size / np.sum(1.0 / x))


def total_return(returns) -> float:
    """The returns linked: (1 + r1)...(1 + rn) - 1."""
    return float(np.prod(1.0 + np.asarray(returns, dtype=float)) - 1.0)


def annualize(total: float, years: float) -> float:
    """(1 + total return)^(1 / years) - 1. Periods under a year are left as
    they are, following the GIPS standards. CFA: Level I, Quantitative
    Methods."""
    if years < 1:
        return total
    return (1.0 + total) ** (1.0 / years) - 1.0


def continuously_compounded(r: float) -> float:
    """ln(1 + r). Continuously compounded returns add across periods.
    CFA: Level I, Quantitative Methods."""
    return float(np.log1p(r))


def real_return(nominal: float, inflation: float) -> float:
    """(1 + nominal) / (1 + inflation) - 1, the gain in buying power.
    CFA: Level I, Quantitative Methods."""
    return (1.0 + nominal) / (1.0 + inflation) - 1.0


def leveraged_return(portfolio: float, borrowing: float, debt_to_equity: float) -> float:
    """r + (debt / equity) x (r - borrowing rate): the return on the
    investor's own money when part of the portfolio is borrowed. CFA: Level
    I, Quantitative Methods."""
    return portfolio + debt_to_equity * (portfolio - borrowing)


def after_tax_return(pretax: float, tax_rate: float) -> float:
    """r x (1 - t). CFA: Level III, Asset Allocation. The trust itself pays
    no tax; the function is for an investor who does."""
    return pretax * (1.0 - tax_rate)


def after_tax_volatility(pretax: float, tax_rate: float) -> float:
    """sigma x (1 - t), since losses are also shared with the tax authority.
    CFA: Level III, Asset Allocation."""
    return pretax * (1.0 - tax_rate)


def time_weighted_return(values, flows) -> float:
    """Links the return of each period, so the size and timing of deposits
    don't matter.

    values has n + 1 entries, the value at each date before that date's
    flow. flows has n + 1 entries, the deposit (+) or withdrawal (-) made
    right after each value is taken; the first is part of the starting
    value and the last is ignored. Each period earns
    values[t + 1] / (values[t] + flows[t]) - 1. CFA: Level I, Quantitative
    Methods."""
    v, f = np.asarray(values, dtype=float), np.asarray(flows, dtype=float)
    if v.size != f.size or v.size < 2:
        raise ValueError("values and flows need the same length, at least 2")
    return float(np.prod(v[1:] / (v[:-1] + f[:-1])) - 1.0)


def money_weighted_return(flows, times) -> float:
    """The internal rate of return: the rate a year that makes the present
    value of the investor's cash flows zero. Money paid in is negative,
    money taken out (and the final value) positive, and times are in years.
    CFA: Level I, Quantitative Methods."""
    c, t = np.asarray(flows, dtype=float), np.asarray(times, dtype=float)
    if not ((c > 0).any() and (c < 0).any()):
        raise ValueError("the flows need at least one payment in and one out")

    def npv(rate: float) -> float:
        return float(np.sum(c / (1.0 + rate) ** t))

    low, high = -0.99, 1.0
    while npv(low) * npv(high) > 0:
        high *= 2
        if high > 1e6:
            raise ValueError("no internal rate of return")
    return float(brentq(npv, low, high, xtol=1e-12))


# ---------------------------------------------------------------------------
# Treasury bill yields
# ---------------------------------------------------------------------------


def tbill_price(discount: float, days: int, face: float = 1.0) -> float:
    """face x (1 - discount x days / 360). Treasury bills are quoted on a bank
    discount basis: a share of face value, on a 360-day year. CFA: Level I,
    Fixed Income."""
    return face * (1.0 - discount * days / 360.0)


def holding_period_yield(price: float, face: float = 1.0) -> float:
    """(face - price) / price, what a bill earns if held to maturity."""
    return (face - price) / price


def money_market_yield(price: float, days: int, face: float = 1.0) -> float:
    """The holding period yield on a 360-day year."""
    return holding_period_yield(price, face) * 360.0 / days


def bond_equivalent_yield(price: float, days: int, face: float = 1.0) -> float:
    """The holding period yield on a 365-day year, so a bill can be compared
    with a bond."""
    return holding_period_yield(price, face) * 365.0 / days


def effective_annual_yield(price: float, days: int, face: float = 1.0) -> float:
    """(1 + holding period yield)^(365 / days) - 1."""
    return (1.0 + holding_period_yield(price, face)) ** (365.0 / days) - 1.0


def tbill_return(discount: float, days_held: float, maturity: int = 91) -> float:
    """What a bill quoted at `discount` earns over days_held calendar days:
    (1 + effective annual yield)^(days / 365) - 1."""
    ear = effective_annual_yield(tbill_price(discount, maturity), maturity)
    return (1.0 + ear) ** (days_held / 365.0) - 1.0
