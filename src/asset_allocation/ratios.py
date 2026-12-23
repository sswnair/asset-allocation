"""Performance ratios.

Every function takes periodic returns (monthly in this project) as decimals:
the portfolio's, and where needed the risk-free rate's and the benchmark's
for the same periods. `periods` is the number of periods in a year (12) and
turns the answer into an annual figure: means are multiplied by it and
standard deviations by its square root.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .returns import annualize, geometric_mean, total_return
from .risk import beta, downside_deviation, max_drawdown, volatility


def _excess(returns, other) -> np.ndarray:
    return np.asarray(returns, dtype=float) - np.asarray(other, dtype=float)


# ---------------------------------------------------------------------------
# Reward for total risk
# ---------------------------------------------------------------------------


def sharpe_ratio(returns, risk_free, periods: int = 12) -> float:
    """(mean return - mean risk-free rate) / standard deviation of the excess
    return (Sharpe, 1966 and 1994). CFA: Level I, Portfolio Management."""
    e = _excess(returns, risk_free)
    return float(e.mean() / np.std(e, ddof=1) * np.sqrt(periods))


def m_squared(returns, benchmark, risk_free, periods: int = 12) -> float:
    """M2 = Sharpe ratio x the benchmark's volatility + the risk-free rate:
    the return the portfolio would have had at the benchmark's risk
    (Modigliani and Modigliani, 1997). CFA: Level I, Portfolio Management."""
    sigma = volatility(_excess(benchmark, risk_free), periods)
    return sharpe_ratio(returns, risk_free, periods) * sigma + float(np.mean(risk_free)) * periods


def m_squared_alpha(returns, benchmark, risk_free, periods: int = 12) -> float:
    """M2 less the benchmark's return. CFA: Level I, Portfolio Management."""
    return m_squared(returns, benchmark, risk_free, periods) - float(np.mean(benchmark)) * periods


# ---------------------------------------------------------------------------
# Reward for market risk
# ---------------------------------------------------------------------------


def treynor_ratio(returns, benchmark, risk_free, periods: int = 12) -> float:
    """(mean return - mean risk-free rate) / beta: the excess return per unit
    of market risk (Treynor, 1965). CFA: Level I, Portfolio Management."""
    e, m = _excess(returns, risk_free), _excess(benchmark, risk_free)
    return float(e.mean() * periods / beta(e, m))


def jensen_alpha(returns, benchmark, risk_free, periods: int = 12) -> float:
    """return - [risk-free + beta x (benchmark - risk-free)]: the return above
    what the CAPM asks for the portfolio's beta (Jensen, 1968). CFA: Level I,
    Portfolio Management."""
    e, m = _excess(returns, risk_free), _excess(benchmark, risk_free)
    return float((e.mean() - beta(e, m) * m.mean()) * periods)


def residual_risk(returns, benchmark, risk_free, periods: int = 12) -> float:
    """The standard deviation of the part of the return the benchmark does not
    explain: e - alpha - beta x m, with n - 2 degrees of freedom."""
    e, m = _excess(returns, risk_free), _excess(benchmark, risk_free)
    b = beta(e, m)
    residual = e - e.mean() - b * (m - m.mean())
    return float(np.sqrt(np.sum(residual**2) / (residual.size - 2) * periods))


def appraisal_ratio(returns, benchmark, risk_free, periods: int = 12) -> float:
    """Jensen's alpha / residual risk (Treynor and Black, 1973). CFA: Level
    III, Performance Measurement."""
    return jensen_alpha(returns, benchmark, risk_free, periods) / residual_risk(returns, benchmark, risk_free, periods)


# ---------------------------------------------------------------------------
# Reward for downside risk
# ---------------------------------------------------------------------------


def sortino_ratio(returns, target, periods: int = 12) -> float:
    """(mean return - target) / target semideviation (Sortino and van der
    Meer, 1991). This project uses the Treasury bill rate as the target.
    CFA: Level III, Performance Measurement."""
    shortfall = downside_deviation(returns, target, periods)
    return float(np.mean(_excess(returns, target)) * periods / shortfall)


def roy_safety_first(expected: float, threshold: float, sigma: float) -> float:
    """(expected return - lowest acceptable return) / standard deviation. The
    portfolio with the highest ratio is the least likely to fall short when
    returns are normal (Roy, 1952). CFA: Level I, Quantitative Methods."""
    return (expected - threshold) / sigma


def shortfall_probability(expected: float, threshold: float, sigma: float) -> float:
    """N(-safety-first ratio): the chance of a return below the threshold
    when returns are normal. CFA: Level I, Quantitative Methods."""
    return float(norm.cdf(-roy_safety_first(expected, threshold, sigma)))


def mar_ratio(returns, periods: int = 12) -> float:
    """Annualized return / largest drawdown, over the whole record. Over the
    last 36 months it is the Calmar ratio. CFA: Level I, Alternative
    Investments."""
    r = np.asarray(returns, dtype=float)
    worst = max_drawdown(np.concatenate([[1.0], np.cumprod(1.0 + r)]))
    growth = annualize(total_return(r), r.size / periods)
    return growth / worst if worst > 0 else float("inf")


def calmar_ratio(returns, periods: int = 12, years: int = 3) -> float:
    """The MAR ratio over the last three years. CFA: Level I, Alternative
    Investments."""
    return mar_ratio(np.asarray(returns, dtype=float)[-years * periods :], periods)


def gain_to_loss(returns) -> float:
    """The average gain / the average loss, over the months with a gain and
    the months with a loss."""
    r = np.asarray(returns, dtype=float)
    return float(r[r > 0].mean() / -r[r < 0].mean())


# ---------------------------------------------------------------------------
# Against a benchmark
# ---------------------------------------------------------------------------


def active_return(returns, benchmark, periods: int = 12) -> float:
    """The mean return less the benchmark's. CFA: Level II, Portfolio
    Management."""
    return float(np.mean(_excess(returns, benchmark)) * periods)


def tracking_error(returns, benchmark, periods: int = 12) -> float:
    """The standard deviation of the active return, or active risk. CFA: Level
    II, Portfolio Management."""
    return volatility(_excess(returns, benchmark), periods)


def information_ratio(returns, benchmark, periods: int = 12) -> float:
    """Active return / tracking error. CFA: Level II, Portfolio Management."""
    return active_return(returns, benchmark, periods) / tracking_error(returns, benchmark, periods)


def batting_average(returns, benchmark) -> float:
    """The share of periods ahead of the benchmark."""
    return float(np.mean(_excess(returns, benchmark) > 0))


def upside_capture(returns, benchmark) -> float:
    """The portfolio's geometric mean return in the periods when the benchmark
    rose, over the benchmark's in the same periods. CFA: Level III,
    Performance Measurement."""
    r, b = np.asarray(returns, dtype=float), np.asarray(benchmark, dtype=float)
    return geometric_mean(r[b > 0]) / geometric_mean(b[b > 0])


def downside_capture(returns, benchmark) -> float:
    """The same for the periods when the benchmark fell: below one, the
    portfolio lost less. CFA: Level III, Performance Measurement."""
    r, b = np.asarray(returns, dtype=float), np.asarray(benchmark, dtype=float)
    return geometric_mean(r[b < 0]) / geometric_mean(b[b < 0])


def capture_ratio(returns, benchmark) -> float:
    """Upside capture / downside capture. Above one, the portfolio takes part
    in more of the rises than the falls. CFA: Level III, Performance
    Measurement."""
    return upside_capture(returns, benchmark) / downside_capture(returns, benchmark)
