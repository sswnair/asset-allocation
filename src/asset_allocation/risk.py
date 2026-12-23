"""Risk measures.

Losses are reported as positive numbers, so a value at risk of 0.12 is a 12%
loss. Weights sum to one. `cov` is a covariance matrix on the same time
scale as the answer (annual in, annual out).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

# ---------------------------------------------------------------------------
# One return series
# ---------------------------------------------------------------------------


def volatility(returns, periods: int = 1) -> float:
    """The sample standard deviation (n - 1), times the square root of the
    periods in a year to annualize it. CFA: Level I, Quantitative Methods."""
    r = np.asarray(returns, dtype=float)
    return float(np.std(r, ddof=1) * np.sqrt(periods))


def mean_absolute_deviation(returns) -> float:
    """The average distance from the mean, signs ignored. CFA: Level I,
    Quantitative Methods."""
    r = np.asarray(returns, dtype=float)
    return float(np.mean(np.abs(r - r.mean())))


def downside_deviation(returns, target=0.0, periods: int = 1) -> float:
    """The target semideviation: sqrt(sum of min(r - target, 0)^2 / n). Only
    returns below the target count, but n is every return, as in the
    Sortino ratio. The target can be one number or one per period. CFA:
    Level I, Quantitative Methods, and Level III, Performance Measurement."""
    r = np.asarray(returns, dtype=float)
    below = np.minimum(r - np.asarray(target, dtype=float), 0.0)
    return float(np.sqrt(np.mean(below**2) * periods))


def coefficient_of_variation(returns) -> float:
    """Standard deviation / mean: risk per unit of return. CFA: Level I,
    Quantitative Methods."""
    r = np.asarray(returns, dtype=float)
    return float(np.std(r, ddof=1) / r.mean())


def skewness(returns) -> float:
    """(1/n) x sum of (r - mean)^3 / s^3. Below zero, the big moves are mostly
    losses. CFA: Level I, Quantitative Methods."""
    r = np.asarray(returns, dtype=float)
    return float(np.mean((r - r.mean()) ** 3) / np.std(r, ddof=1) ** 3)


def excess_kurtosis(returns) -> float:
    """(1/n) x sum of (r - mean)^4 / s^4 - 3. Above zero, big moves are more
    common than in a normal distribution. CFA: Level I, Quantitative
    Methods."""
    r = np.asarray(returns, dtype=float)
    return float(np.mean((r - r.mean()) ** 4) / np.std(r, ddof=1) ** 4 - 3.0)


def covariance(x, y) -> float:
    """Sum of (x - mean x)(y - mean y) / (n - 1). CFA: Level I."""
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(np.sum((a - a.mean()) * (b - b.mean())) / (a.size - 1))


def correlation(x, y) -> float:
    """Covariance / (standard deviation of x times that of y). CFA: Level I."""
    return covariance(x, y) / (volatility(x) * volatility(y))


def beta(returns, market) -> float:
    """Covariance with the market / variance of the market. CFA: Level I,
    Portfolio Management."""
    return covariance(returns, market) / covariance(market, market)


# ---------------------------------------------------------------------------
# Drawdowns
# ---------------------------------------------------------------------------


def drawdowns(values) -> np.ndarray:
    """Each value over the highest value so far, less one: 0 at a peak, -0.2
    when 20% below it. CFA: Level III, Performance Measurement."""
    v = np.asarray(values, dtype=float)
    return v / np.maximum.accumulate(v) - 1.0


def max_drawdown(values) -> float:
    """The largest fall from a peak, as a positive number."""
    return float(-drawdowns(values).min())


def longest_drawdown(values) -> int:
    """The longest run of periods spent below an earlier peak: the drawdown
    duration, from the first period under the peak to the last."""
    longest = run = 0
    for below in drawdowns(values) < -1e-12:
        run = run + 1 if below else 0
        longest = max(longest, run)
    return longest


# ---------------------------------------------------------------------------
# A portfolio of assets
# ---------------------------------------------------------------------------


def portfolio_return(weights, expected) -> float:
    """Sum of weight x expected return. CFA: Level I, Portfolio Management."""
    return float(np.dot(weights, expected))


def portfolio_volatility(weights, cov) -> float:
    """sqrt(w' C w). With two assets this is
    sqrt(w1^2 s1^2 + w2^2 s2^2 + 2 w1 w2 rho s1 s2). CFA: Level I, Portfolio
    Management."""
    w = np.asarray(weights, dtype=float)
    return float(np.sqrt(max(w @ np.asarray(cov) @ w, 0.0)))


def diversification_ratio(weights, cov) -> float:
    """Portfolio volatility / the weighted average of the assets' own
    volatilities. Below one, diversification has removed risk. CFA: Level I,
    Portfolio Management."""
    c = np.asarray(cov, dtype=float)
    return portfolio_volatility(weights, c) / float(np.dot(weights, np.sqrt(np.diag(c))))


def marginal_contribution(weights, cov) -> np.ndarray:
    """MCTR = beta of the asset to the portfolio x portfolio volatility
    = (C w) / sigma. The change in volatility for a small increase in the
    weight. CFA: Level III, Asset Allocation (risk budgeting)."""
    w, c = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    return c @ w / portfolio_volatility(w, c)


def risk_contribution(weights, cov) -> np.ndarray:
    """ACTR = weight x MCTR. The contributions add up to the portfolio's
    volatility. CFA: Level III, Asset Allocation (risk budgeting)."""
    return np.asarray(weights, dtype=float) * marginal_contribution(weights, cov)


def excess_return_to_mctr(weights, cov, expected, risk_free: float) -> np.ndarray:
    """(expected return - risk-free rate) / MCTR for each asset. When every
    ratio equals the portfolio's Sharpe ratio, no trade between assets can
    raise it. CFA: Level III, Asset Allocation (risk budgeting)."""
    return (np.asarray(expected, dtype=float) - risk_free) / marginal_contribution(weights, cov)


# ---------------------------------------------------------------------------
# Value at risk
# ---------------------------------------------------------------------------


def parametric_var(mean: float, sigma: float, confidence: float = 0.95) -> float:
    """z x sigma - mean: the loss a normal distribution exceeds with
    probability 1 - confidence. CFA: Level II, Portfolio Management."""
    return float(norm.ppf(confidence) * sigma - mean)


def parametric_cvar(mean: float, sigma: float, confidence: float = 0.95) -> float:
    """sigma x density(z) / (1 - confidence) - mean: the average loss beyond
    the value at risk when returns are normal. CFA: Level II, Portfolio
    Management."""
    z = norm.ppf(confidence)
    return float(sigma * norm.pdf(z) / (1.0 - confidence) - mean)


def historical_var(returns, confidence: float = 0.95) -> float:
    """The historical simulation method: the loss at the (1 - confidence)
    percentile of past returns. CFA: Level II, Portfolio Management."""
    return float(-np.quantile(np.asarray(returns, dtype=float), 1.0 - confidence))


def historical_cvar(returns, confidence: float = 0.95) -> float:
    """The average of the worst (1 - confidence) share of past returns. A
    return that straddles the cutoff counts in part, so the measure is the
    one the linear program in `frontier` minimizes (Rockafellar and Uryasev,
    2000). CFA: Level II, Portfolio Management (expected shortfall)."""
    losses = np.sort(-np.asarray(returns, dtype=float))[::-1]
    count = losses.size * (1.0 - confidence)
    whole = int(np.floor(count + 1e-9))
    tail = losses[:whole].sum()
    if whole < losses.size:
        tail += (count - whole) * losses[whole]
    return float(tail / count)


def monte_carlo_var(
    mean: float, sigma: float, confidence: float = 0.95, draws: int = 200_000, seed: int = 20261222
) -> float:
    """The Monte Carlo method: draws normal returns and reads the percentile.
    It should land on the parametric figure, and is used to check it.
    CFA: Level II, Portfolio Management."""
    sample = np.random.default_rng(seed).normal(mean, sigma, draws)
    return historical_var(sample, confidence)


def marginal_var(weights, cov, confidence: float = 0.95) -> np.ndarray:
    """z x MCTR: the change in value at risk for a small increase in an
    asset's weight, with the mean left out. CFA: Level II, Portfolio
    Management."""
    return float(norm.ppf(confidence)) * marginal_contribution(weights, cov)


def component_var(weights, cov, confidence: float = 0.95) -> np.ndarray:
    """Weight x marginal value at risk. The components add up to the
    portfolio's value at risk. CFA: Level II, Portfolio Management."""
    return np.asarray(weights, dtype=float) * marginal_var(weights, cov, confidence)


def incremental_var(weights, new_weights, cov, confidence: float = 0.95) -> float:
    """The value at risk after a trade less the value at risk before it. CFA:
    Level II, Portfolio Management."""
    z = float(norm.ppf(confidence))
    return z * (portfolio_volatility(new_weights, cov) - portfolio_volatility(weights, cov))


def relative_var(weights, benchmark, cov, confidence: float = 0.95) -> float:
    """z x tracking error: how far the portfolio could fall behind its
    benchmark. CFA: Level II, Portfolio Management."""
    active = np.asarray(weights, dtype=float) - np.asarray(benchmark, dtype=float)
    return float(norm.ppf(confidence)) * portfolio_volatility(active, cov)


# ---------------------------------------------------------------------------
# Volatility that moves with the market
# ---------------------------------------------------------------------------


def ewma_variance(returns, decay: float = 0.94, start: int = 20) -> np.ndarray:
    """The exponentially weighted variance after each return:
    v[t] = decay x v[t - 1] + (1 - decay) x r[t]^2, so the last entry is the
    forecast for the next period. The first value is the mean square of the
    first `start` returns. 0.94 is RiskMetrics' setting for daily returns
    (J.P. Morgan, 1996). CFA: Level III, Capital Market Expectations."""
    r2 = np.asarray(returns, dtype=float) ** 2
    out = np.empty(r2.size)
    v = float(np.mean(r2[: max(1, min(start, r2.size))]))
    for t, x in enumerate(r2):
        v = decay * v + (1.0 - decay) * x
        out[t] = v
    return out


def garch_filter(returns, omega: float, alpha: float, beta_: float) -> np.ndarray:
    """GARCH(1,1) variances (Bollerslev, 1986): v[t + 1] = omega
    + alpha x r[t]^2 + beta x v[t]. Entry t is the forecast made after
    return t. The first forecast starts from the long-run variance."""
    r2 = np.asarray(returns, dtype=float) ** 2
    v = float(np.mean(r2))
    out = np.empty(r2.size)
    for t, x in enumerate(r2):
        v = omega + alpha * x + beta_ * v
        out[t] = v
    return out


def garch_fit(returns) -> tuple[float, float, float]:
    """(omega, alpha, beta) of a GARCH(1,1) by maximum likelihood with normal
    shocks. The long-run variance is set to the sample's (variance
    targeting), so only alpha and beta are searched, with alpha + beta < 1.
    CFA: Level III, Capital Market Expectations."""
    r = np.asarray(returns, dtype=float)
    r = r - r.mean()
    target = float(np.mean(r**2))

    def cost(p) -> float:
        a, b = p
        if a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        v = garch_filter(r, target * (1 - a - b), a, b)
        v = np.concatenate([[target], v[:-1]])
        return float(0.5 * np.sum(np.log(v) + r**2 / v))

    best = min(
        (
            minimize(cost, x0, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-4})
            for x0 in ((0.05, 0.90), (0.10, 0.85))
        ),
        key=lambda o: o.fun,
    )
    a, b = float(best.x[0]), float(best.x[1])
    return target * (1 - a - b), a, b


def garch_forecast(next_variance: float, omega: float, alpha: float, beta_: float, days: int) -> float:
    """The average variance expected over the next `days` days. Each day's
    forecast moves toward the long-run level at the rate alpha + beta."""
    persistence = alpha + beta_
    long_run = omega / (1.0 - persistence)
    k = np.arange(days)
    return float(np.mean(long_run + persistence**k * (next_variance - long_run)))
