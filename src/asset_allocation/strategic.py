"""Strategic allocation: long-term mixes, and the same goals pursued with
estimates that are refreshed every month.

Both start from a goal (the highest return, the lowest risk, the best of one
ratio) and the limits CalPERS' own staff used in the 2026 study. They differ
in where the inputs come from:

- a long-term mix uses the board's published assumptions, brought up to date
  for what prices have done since;
- an adaptive mix uses the last three years of prices, and is worked out
  again at every month end.
"""

from __future__ import annotations

import numpy as np

from .estimates import remaining_return
from .frontier import Frontier, best_sortino, lowest_cvar, risk_parity
from .inputs import N, Inputs
from .policy import Assumptions

GOALS = {
    "return": "Maximum return",
    "risk": "Minimum risk",
    "sharpe": "Maximum Sharpe",
    "sortino": "Maximum Sortino",
    "treynor": "Maximum Treynor",
    "cvar": "Minimum tail loss",
    "parity": "Equal risk",
}


def solve(goal: str, mean, cov, cash: float, beta, months, low, high) -> np.ndarray:
    """The mix of the five risky classes that is best for one goal.

    mean and cov are annual, and months holds monthly returns less Treasury
    bills, one row per scenario, for the two goals that look at losses. The
    equal risk mix has no use for limits and ignores them."""
    if goal == "parity":
        return risk_parity(cov)
    f = Frontier(mean, cov, low, high)
    if goal == "return":
        return f.highest_return()
    if goal == "risk":
        return f.lowest_risk()
    if goal == "sharpe":
        return f.best_sharpe(cash)
    if goal == "treynor":
        return f.best_treynor(beta, cash)
    if goal == "sortino":
        return best_sortino(months, low, high, f.best_sharpe(cash))
    if goal == "cvar":
        return lowest_cvar(months, low, high)
    raise ValueError(f"unknown goal {goal}")


def adaptive(goal: str, known: Inputs, low, high) -> np.ndarray:
    """One goal solved on what was known on a day: six class weights, with
    nothing in cash. The monthly scenarios are recentered on the shrunk
    means, so every goal works from the same expected returns."""
    months = known.months - known.months.mean(axis=0) + (known.mean - known.cash) / 12
    return np.append(solve(goal, known.mean, known.cov, known.cash, known.beta, months, low, high), 0.0)


# ---------------------------------------------------------------------------
# The board's assumptions, kept current
# ---------------------------------------------------------------------------


def refreshed(board: Assumptions, horizon: int, elapsed: float, growth) -> np.ndarray:
    """The compound return each class still has to earn to end where the board
    expected, given its growth of 1 since the assumptions' date. See
    `estimates.remaining_return`."""
    return np.array([remaining_return(r, horizon, elapsed, g) for r, g in zip(board.compound[horizon], growth)])


def reshape(months, mean, sigma) -> np.ndarray:
    """Past monthly returns rescaled so each class has the monthly mean and
    volatility asked for. The shape of history stays: which classes fell
    together, and how far the bad months were from the rest."""
    x = np.asarray(months, dtype=float)
    return (x - x.mean(axis=0)) / x.std(axis=0, ddof=1) * np.asarray(sigma) + np.asarray(mean)


def long_term(goal: str, average, cov, months, policy_weights, low, high) -> np.ndarray:
    """One goal solved on the board's assumptions: six class weights.

    average holds arithmetic expected returns for all six classes, cov their
    covariance, and months the reshaped monthly scenarios less cash."""
    average, cov = np.asarray(average, dtype=float), np.asarray(cov, dtype=float)[:N, :N]
    w = np.asarray(policy_weights, dtype=float)[:N]
    beta = cov @ w / (w @ cov @ w)
    return np.append(solve(goal, average[:N], cov, float(average[N]), beta, months, low, high), 0.0)
