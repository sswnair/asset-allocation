"""The Leader: hold whichever approach has done best lately.

At each month end it ranks the approaches by their Sharpe ratio over the last
three years, after costs, and moves to the first. It only uses results known
on the day, so its record shows what following the winner has been worth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .engine import Run
from .inputs import WINDOW

MINIMUM = 252  # trading days of results before it starts to choose


@dataclass
class Leader:
    run: Run
    chosen: pd.Series  # name held after each month end
    today: str  # who leads on the last day


def trailing_sharpe(returns: np.ndarray, cash: np.ndarray, day: int, window: int) -> np.ndarray:
    """Sharpe ratios over the window that ends on `day`, one per column."""
    x = returns[max(1, day - window + 1) : day + 1]
    e = x - cash[max(1, day - window + 1) : day + 1, None]
    return e.mean(axis=0) / e.std(axis=0, ddof=1) * np.sqrt(252)


def follow(
    runs: dict[str, Run], cash: np.ndarray, choices: np.ndarray, default: str, cost: float, window: int = WINDOW
) -> Leader:
    """runs share the same dates; cash has the bill return of each of those
    days, and choices the positions (counted from the first date) of the
    month ends. A switch happens at the next close and pays for the trades
    between the two portfolios. Until a year of results exists it holds
    the default."""
    names = list(runs)
    returns = np.column_stack([runs[n].returns().to_numpy() for n in names])
    dates = runs[default].value.index
    held = names.index(default)
    picks = {
        int(t): int(np.argmax(trailing_sharpe(returns, cash, t, window))) if t >= MINIMUM else held for t in choices
    }
    value, order = 1.0, None
    values, weights = np.empty(len(dates)), np.empty((len(dates), runs[default].weights.shape[1]))
    traded, chosen = [], {}
    for t in range(len(dates)):
        if t:
            value *= 1.0 + returns[t, held]
        if order is not None and order != held:
            turnover = float(np.abs(runs[names[order]].weights[t] - runs[names[held]].weights[t]).sum())
            value *= 1.0 - cost * turnover
            traded.append((dates[t], turnover, cost * turnover))
            held = order
        values[t], weights[t] = value, runs[names[held]].weights[t]
        order = picks.get(t)
        if order is not None:
            chosen[dates[t]] = names[order]
    trades = pd.DataFrame(
        [x[1:] for x in traded],
        index=pd.DatetimeIndex([x[0] for x in traded], name="date"),
        columns=["turnover", "cost"],
        dtype=float,
    )
    last = len(dates) - 1
    today = names[int(np.argmax(trailing_sharpe(returns, cash, last, window)))] if last >= MINIMUM else default
    return Leader(Run(pd.Series(values, index=dates), weights, trades, None), pd.Series(chosen, dtype=object), today)
