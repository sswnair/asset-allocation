"""What an investor could have known at the close of one day.

Every adaptive, tactical and dynamic decision is made from an `Inputs` built
here, and an `Inputs` only ever reads rows up to its day. The tests change
later prices and check that nothing moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimates import jorion, ledoit_wolf
from .market import TRADING_DAYS, Market
from .policy import RISKY
from .returns import effective_annual_yield, tbill_price

MONTH = 21  # trading days
WINDOW = 756  # trading days in the estimation window, three years
N = len(RISKY)


@dataclass(frozen=True)
class Inputs:
    """Annual figures for the five risky classes, estimated on the window that
    ends on the day.

    mean: average returns, pulled toward the lowest risk mix's (Jorion).
    cov: covariance, pulled toward one average correlation (Ledoit-Wolf).
    cash: the Treasury bill yield on the day.
    beta: each class's beta to the policy mix.
    months: overlapping 21-day returns less Treasury bills, one row per day.
    """

    day: int
    mean: np.ndarray
    cov: np.ndarray
    cash: float
    beta: np.ndarray
    months: np.ndarray
    raw_mean: np.ndarray
    mean_shrinkage: float
    cov_shrinkage: float


class History:
    """Precomputes the running sums every Inputs needs."""

    def __init__(self, market: Market, window: int = WINDOW):
        self.market, self.window = market, window
        self.classes = market.classes.to_numpy()
        self.logs = np.vstack([np.zeros((1, self.classes.shape[1])), np.cumsum(np.log1p(self.classes), axis=0)])
        cash = np.concatenate([[0.0], np.cumsum(np.log1p(market.cash.to_numpy()))])
        rolled = (
            np.expm1(self.logs[MONTH:] - self.logs[:-MONTH])[:, :N] - np.expm1(cash[MONTH:] - cash[:-MONTH])[:, None]
        )
        self.months = np.vstack([np.full((MONTH - 1, N), np.nan), rolled])
        self.bills = market.bills.to_numpy()

    def growth(self, day: int, back: int, skip: int = 0) -> np.ndarray:
        """Total return of the six classes over `back` trading days ending
        `skip` days before `day`."""
        return np.expm1(self.logs[day + 1 - skip] - self.logs[day + 1 - back])

    def bill_yield(self, day: int) -> float:
        return effective_annual_yield(tbill_price(self.bills[day], 91), 91)

    def first_day(self) -> int:
        """The first day with a full window behind it."""
        return self.window - 1

    def at(self, day: int, policy_weights) -> Inputs:
        if day < self.window - 1:
            raise ValueError("not enough history before that day")
        x = self.classes[day - self.window + 1 : day + 1, :N]
        cov, cov_share = ledoit_wolf(x)
        mean, mean_share = jorion(x.mean(axis=0), cov, self.window)
        w = np.asarray(policy_weights, dtype=float)[:N]
        w = w / w.sum()
        return Inputs(
            day=day,
            mean=mean * TRADING_DAYS,
            cov=cov * TRADING_DAYS,
            cash=self.bill_yield(day),
            beta=cov @ w / (w @ cov @ w),
            months=self.months[day - self.window + MONTH : day + 1],
            raw_mean=x.mean(axis=0) * TRADING_DAYS,
            mean_shrinkage=mean_share,
            cov_shrinkage=cov_share,
        )
