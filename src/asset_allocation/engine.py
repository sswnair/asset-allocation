"""A daily simulation of holding and trading a portfolio of funds.

A plan sees prices up to a day's close and may ask for new weights. The trade
happens at the next day's close, so no decision uses a price that was not
known when it was made. Every trade costs a share of the value traded, and
between trades the weights drift with prices.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import MEMBERSHIP

# A plan gets the day's position, the fund weights held at the close and the
# portfolio's value, and returns new fund weights or None to leave them.
Plan = Callable[[int, np.ndarray, float], "np.ndarray | None"]


@dataclass
class Run:
    """value: growth of 1 from the first day, after costs.
    weights: fund weights at each close, after any trade.
    trades: turnover (value bought plus value sold, as a share of the
    portfolio) and cost of each trading day.
    order: weights the plan asked for on the last day, to trade next."""

    value: pd.Series
    weights: np.ndarray
    trades: pd.DataFrame
    order: np.ndarray | None

    def returns(self) -> pd.Series:
        return self.value.pct_change().fillna(0.0)

    def class_weights(self) -> np.ndarray:
        """Weights by asset class at each close."""
        return self.weights @ MEMBERSHIP.T


def simulate(
    returns: np.ndarray, dates: pd.DatetimeIndex, first: int, start: np.ndarray, plan: Plan, cost: float
) -> Run:
    """Holds `start` from the close of day `first` and follows the plan from
    that day on. `returns` is days by funds, and `cost` the share of the
    value traded that is lost."""
    n = len(dates)
    held, value, order = np.asarray(start, dtype=float).copy(), 1.0, None
    values, weights = np.empty(n - first), np.empty((n - first, len(held)))
    traded, turnovers, costs = [], [], []
    for t in range(first, n):
        if t > first:
            grown = held * (1.0 + returns[t])
            total = grown.sum()
            value *= total
            held = grown / total
            if order is not None:
                turnover = float(np.abs(order - held).sum())
                value *= 1.0 - cost * turnover
                held = order
                traded.append(dates[t])
                turnovers.append(turnover)
                costs.append(cost * turnover)
        values[t - first], weights[t - first] = value, held
        order = plan(t, held, value)
    trades = pd.DataFrame(
        {"turnover": turnovers, "cost": costs}, index=pd.DatetimeIndex(traded, name="date"), dtype=float
    )
    return Run(pd.Series(values, index=dates[first:]), weights, trades, order)


def on_schedule(targets: dict[int, np.ndarray]) -> Plan:
    """A plan that asks for the given weights on the given days."""
    return lambda t, held, value: targets.get(t)
