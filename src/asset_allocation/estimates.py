"""Expected returns and covariances: the inputs to every optimizer."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Covariance
# ---------------------------------------------------------------------------


def ledoit_wolf(returns) -> tuple[np.ndarray, float]:
    """The sample covariance pulled toward one with the same variances and
    every correlation at the average, C = d x target + (1 - d) x sample. The
    share d comes from the data (Ledoit and Wolf, 2004, "Honey, I Shrunk the
    Sample Covariance Matrix"). Returns the matrix, per period, and d.

    A sample matrix takes chance patterns for facts and an optimizer bets
    on them; shrinking tempers that. CFA: Level III, Capital Market
    Expectations."""
    x = np.asarray(returns, dtype=float)
    t, n = x.shape
    x = x - x.mean(axis=0)
    sample = x.T @ x / t
    if n == 1:
        return sample, 0.0
    var = np.diag(sample)
    sd = np.sqrt(var)
    average = ((sample / np.outer(sd, sd)).sum() - n) / (n * (n - 1))
    target = average * np.outer(sd, sd)
    np.fill_diagonal(target, var)
    noise = (x**2).T @ (x**2) / t - sample**2
    theta = (x**3).T @ x / t - var[:, None] * sample
    np.fill_diagonal(theta, 0.0)
    together = np.trace(noise) + average * float((theta * np.outer(1.0 / sd, sd)).sum())
    distance = float(((sample - target) ** 2).sum())
    d = 0.0 if distance == 0 else float(np.clip((noise.sum() - together) / distance / t, 0.0, 1.0))
    return d * target + (1.0 - d) * sample, d


# ---------------------------------------------------------------------------
# Expected returns from past returns
# ---------------------------------------------------------------------------


def jorion(mean, cov, count: int) -> tuple[np.ndarray, float]:
    """Past average returns pulled toward the return of the minimum variance
    mix, by a share that is larger when the averages are close together
    compared with their noise (Jorion, 1986):

        d = (n + 2) / [(n + 2) + T x (m - m0)' C^-1 (m - m0)]

    mean and cov are per period and T is the number of periods. Returns the
    shrunk means and d. CFA: Level III, Capital Market Expectations
    (shrinkage estimators)."""
    m, c = np.asarray(mean, dtype=float), np.asarray(cov, dtype=float)
    inverse = np.linalg.inv(c)
    ones = np.ones(m.size)
    anchor = float(ones @ inverse @ m / (ones @ inverse @ ones))
    gap = m - anchor
    d = (m.size + 2) / ((m.size + 2) + count * float(gap @ inverse @ gap))
    return (1.0 - d) * m + d * anchor, float(d)


# ---------------------------------------------------------------------------
# Expected returns from weights, views and prices
# ---------------------------------------------------------------------------


def implied_risk_aversion(expected_excess: float, sigma: float) -> float:
    """Expected excess return / variance: the risk aversion of an investor
    for whom the portfolio is already the best one."""
    return expected_excess / sigma**2


def implied_returns(weights, cov, risk_aversion: float, risk_free: float) -> np.ndarray:
    """Reverse optimization: risk-free + risk aversion x C w, the returns that
    would make these weights the best choice (Sharpe, 1974; Black and
    Litterman, 1992). CFA: Level III, Asset Allocation."""
    return risk_free + risk_aversion * np.asarray(cov, dtype=float) @ np.asarray(weights, dtype=float)


def black_litterman(prior, cov, picks, views, view_variance, tau: float) -> np.ndarray:
    """Blends the implied returns with views (Black and Litterman, 1992):

        [(tau C)^-1 + P' O^-1 P]^-1 [(tau C)^-1 prior + P' O^-1 Q]

    picks (P) has one row per view and one column per asset, views (Q) the
    return each row is expected to have, and view_variance the diagonal of
    O, the uncertainty of each view. tau scales the uncertainty of the
    prior. CFA: Level III, Asset Allocation."""
    p, q = np.atleast_2d(np.asarray(picks, dtype=float)), np.asarray(views, dtype=float)
    precision = np.linalg.inv(tau * np.asarray(cov, dtype=float))
    weight = p.T / np.asarray(view_variance, dtype=float)
    return np.linalg.solve(precision + weight @ p, precision @ np.asarray(prior, dtype=float) + weight @ q)


def remaining_return(assumed: float, horizon: float, elapsed: float, growth: float) -> float:
    """What is left of a long-run return assumption after prices have moved.

    An assumption of `assumed` a year for `horizon` years implies a value at
    the horizon of (1 + assumed)^horizon. If that end value still stands,
    and one dollar has already grown to `growth` after `elapsed` years, the
    years left must earn

        [(1 + assumed)^horizon / growth]^(1 / (horizon - elapsed)) - 1.

    When prices run ahead of the assumption, the expected return falls, and
    the other way round. This is how the project keeps CalPERS' published
    assumptions current between studies."""
    if not 0 <= elapsed < horizon:
        raise ValueError("elapsed must be between 0 and the horizon")
    return float(((1.0 + assumed) ** horizon / growth) ** (1.0 / (horizon - elapsed)) - 1.0)


def grinold_kroner(
    dividend_yield: float,
    inflation: float,
    real_growth: float,
    share_change: float = 0.0,
    valuation_change: float = 0.0,
) -> float:
    """Expected equity return = dividend yield - change in shares outstanding
    + inflation + real earnings growth + change in the P/E ratio, all a
    year (Grinold and Kroner, 2002). CFA: Level III, Capital Market
    Expectations."""
    return dividend_yield - share_change + inflation + real_growth + valuation_change


def singer_terhaar(sigma: float, correlation: float, market_sharpe: float, integration: float) -> float:
    """The risk premium when a market is partly integrated with the world:

        integration x correlation x sigma x S + (1 - integration) x sigma x S

    where S is the Sharpe ratio of the global market portfolio (Singer and
    Terhaar, 1997). CFA: Level III, Capital Market Expectations."""
    segmented = sigma * market_sharpe
    return integration * correlation * segmented + (1.0 - integration) * segmented
