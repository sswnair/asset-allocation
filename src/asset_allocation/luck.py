"""Was it skill or luck? Tests on performance that allow for chance, for
returns that are not normal, and for having tried many strategies."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .risk import excess_kurtosis, skewness


def regress(y, x, lags: int = 4) -> dict:
    """Ordinary least squares of y on x with a constant, and t-statistics from
    Newey and West (1987) standard errors, which allow for changing
    volatility and for returns that lean on the months before. CFA: Level
    II, Quantitative Methods.

    Returns the constant ("alpha"), "betas", "t" (alpha first), "r2",
    "residuals"."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    x = x[:, None] if x.ndim == 1 else x
    full = np.column_stack([np.ones(len(y)), x])
    inverse = np.linalg.inv(full.T @ full)
    b = inverse @ full.T @ y
    e = y - full @ b
    scores = full * e[:, None]
    middle = scores.T @ scores
    for lag in range(1, lags + 1):
        part = scores[lag:].T @ scores[:-lag]
        middle += (1.0 - lag / (lags + 1.0)) * (part + part.T)
    se = np.sqrt(np.diag(inverse @ middle @ inverse) * len(y) / (len(y) - full.shape[1]))
    return {"alpha": float(b[0]), "betas": b[1:], "t": b / se, "r2": float(1.0 - e.var() / y.var()), "residuals": e}


def mean_t_stat(returns, lags: int = 4) -> float:
    """The t-statistic of the average return, with Newey-West errors. For
    active returns it asks whether the strategy beat its benchmark by more
    than chance. CFA: Level III, Performance Measurement."""
    r = np.asarray(returns, dtype=float)
    return float(regress(r, np.zeros((r.size, 0)), lags)["t"][0])


def probabilistic_sharpe(excess, hurdle: float) -> float:
    """The probability that the true Sharpe ratio is above `hurdle`, given the
    length, skew and fat tails of the record (Bailey and Lopez de Prado,
    2012). Both are per period, not annual:

        N[(S - hurdle) sqrt(n - 1) / sqrt(1 - skew x S + (kurtosis - 1) / 4 x S^2)]"""
    e = np.asarray(excess, dtype=float)
    s = e.mean() / np.std(e, ddof=1)
    spread = 1.0 - skewness(e) * s + (excess_kurtosis(e) + 2.0) / 4.0 * s**2
    return float(norm.cdf((s - hurdle) * np.sqrt(e.size - 1) / np.sqrt(spread)))


def expected_best_sharpe(sharpes) -> float:
    """The highest Sharpe ratio to expect by chance from this many strategies
    with no skill, given how spread out their ratios are (Bailey and Lopez
    de Prado, 2014)."""
    s = np.asarray(sharpes, dtype=float)
    n = s.size
    euler = 0.5772156649015329
    return float(np.std(s, ddof=1) * ((1 - euler) * norm.ppf(1 - 1.0 / n) + euler * norm.ppf(1 - 1.0 / (n * np.e))))


def deflated_sharpe(excess, all_sharpes) -> float:
    """The probabilistic Sharpe ratio with the hurdle set to the best result
    luck alone would give after trying this many strategies. Below 0.95 the
    winner could be luck."""
    return probabilistic_sharpe(excess, expected_best_sharpe(all_sharpes))


def sharpe_difference(a, b, draws: int = 5000, block: int = 6, seed: int = 20261222) -> dict:
    """Is strategy a's Sharpe ratio really higher than b's? Resamples months
    in circular blocks, the same months for both, and compares the spread of
    the resampled differences with the one observed (a bootstrap test in the
    spirit of Ledoit and Wolf, 2008). a and b are excess returns. Returns
    the difference per period, a two-sided p-value and a 95% interval."""
    x = np.column_stack([np.asarray(a, dtype=float), np.asarray(b, dtype=float)])
    n = len(x)
    rng = np.random.default_rng(seed)

    def ratio(sample):
        return sample.mean(axis=-2) / sample.std(axis=-2, ddof=1)

    seen = ratio(x)
    gap = float(seen[0] - seen[1])
    starts = rng.integers(0, n, size=(draws, int(np.ceil(n / block))))
    index = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    sims = ratio(x[index])
    gaps = sims[:, 0] - sims[:, 1]
    p = (1.0 + float(np.sum(np.abs(gaps - gap) >= abs(gap)))) / (draws + 1.0)
    low, high = np.quantile(gaps, [0.025, 0.975])
    return {"difference": gap, "p": p, "low": float(low), "high": float(high)}
