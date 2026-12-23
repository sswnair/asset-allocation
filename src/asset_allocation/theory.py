"""Portfolio theory: utility, the capital allocation line and the CAPM."""

from __future__ import annotations

import numpy as np

from .risk import beta, covariance


def utility(expected: float, sigma: float, risk_aversion: float) -> float:
    """U = E(R) - 0.5 x A x sigma^2, with decimals. A is the investor's risk
    aversion: 2 is relaxed, 8 is cautious, 0 cares only about return. U is
    also the certainty equivalent, the riskless return the investor would
    swap the portfolio for. CFA: Level I, Portfolio Management."""
    return expected - 0.5 * risk_aversion * sigma**2


def risky_share(expected: float, risk_free: float, sigma: float, risk_aversion: float) -> float:
    """(E(R) - risk-free) / (A x sigma^2): how much to put in the risky
    portfolio, with the rest in Treasury bills. Above one means borrowing.
    CFA: Level I, Portfolio Management."""
    return (expected - risk_free) / (risk_aversion * sigma**2)


def capital_allocation_line(risk_free: float, expected: float, sigma: float, target_sigma: float) -> float:
    """risk-free + (E(R) - risk-free) / sigma x target sigma: the expected
    return of a mix of Treasury bills and one risky portfolio with the
    volatility asked for. With the market portfolio it is the capital market
    line. CFA: Level I, Portfolio Management."""
    return risk_free + (expected - risk_free) / sigma * target_sigma


def capm(risk_free: float, beta_: float, market: float) -> float:
    """risk-free + beta x (E(market) - risk-free): the security market line.
    CFA: Level I, Portfolio Management."""
    return risk_free + beta_ * (market - risk_free)


def systematic_share(returns, market) -> float:
    """beta^2 x market variance / total variance: the R-squared of the
    regression on the market, the share of risk that diversification cannot
    remove. The rest is nonsystematic. CFA: Level I, Portfolio Management."""
    return beta(returns, market) ** 2 * covariance(market, market) / covariance(returns, returns)


def geometric_from_arithmetic(arithmetic: float, sigma: float) -> float:
    """Mean - variance / 2: what compounds, given the average. CFA: Level
    III, Asset Allocation."""
    return arithmetic - sigma**2 / 2.0


def arithmetic_from_geometric(geometric: float, sigma: float) -> float:
    """Mean + variance / 2, the inverse. Published long-run assumptions are
    usually geometric, and portfolio math needs arithmetic means."""
    return geometric + sigma**2 / 2.0


def effective_assets(weights) -> float:
    """1 / sum of squared weights, the reciprocal of the Herfindahl index: how
    many equal positions the portfolio is as spread out as. CFA: Level III,
    Portfolio Construction."""
    w = np.asarray(weights, dtype=float)
    return float(1.0 / np.sum(w**2))
