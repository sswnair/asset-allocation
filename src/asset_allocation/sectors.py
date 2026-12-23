"""Sector allocation inside the equity part of the portfolio.

The starting point is the market: each sector's share of the world index, as
reported by the holdings of a fund that tracks it. The tilt moves up to five
points toward sectors with stronger momentum and away from weaker ones. The
trust sets no limits by sector, so the five points are this project's
setting, borrowed from the trust's limit for equities as a whole.

Real estate companies are left out of the split, because the trust holds
them as an asset class of their own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .inputs import MONTH
from .market import SECTOR_FUNDS, Market
from .tactical import YEAR, scores

SECTORS = tuple(SECTOR_FUNDS)
LIMIT = 0.05


def market_split(table: pd.DataFrame, on: pd.Timestamp) -> np.ndarray:
    """The latest sector weights known on a date, for the ten sectors with a
    fund, scaled to add up to one."""
    known = table.loc[table.index <= on]
    if known.empty:
        raise ValueError(f"no sector weights on or before {on:%Y-%m-%d}")
    w = known.iloc[-1][list(SECTORS)].to_numpy(dtype=float)
    return w / w.sum()


def tilt(split, score, limit: float = LIMIT) -> np.ndarray:
    """Market weight + limit x score / 2, with scores running from -2 to 2.
    No sector moves more than the limit or below zero. What the floors and
    caps leave over is spread evenly over the sectors that can still move,
    so the weights add up to one."""
    w, s = np.asarray(split, dtype=float), np.asarray(score, dtype=float)
    low, high = np.maximum(w - limit, 0.0), w + limit
    wish = w + limit * s / 2.0
    a, b = -1.0, 1.0
    for _ in range(100):
        shift = (a + b) / 2.0
        if np.clip(wish + shift, low, high).sum() > 1.0:
            b = shift
        else:
            a = shift
    return np.clip(wish + (a + b) / 2.0, low, high)


def sector_momentum(market: Market, day: int) -> np.ndarray:
    """Each sector fund's return over the last twelve months, skipping the
    latest one, over its volatility: the same signal as for asset classes."""
    x = market.funds[list(SECTOR_FUNDS.values())].to_numpy()[day - YEAR + 1 : day + 1]
    past = np.prod(1.0 + x[:-MONTH], axis=0) - 1.0
    return past / (x.std(axis=0, ddof=1) * np.sqrt(YEAR))


def sector_split(
    market: Market, table: pd.DataFrame, day: int, limit: float = LIMIT
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(market weights, momentum scores, tilted weights) on a day, or None
    before the first sector weights, in October 2011."""
    if table.index[0] > market.dates[day]:
        return None
    base = market_split(table, market.dates[day])
    score = scores(sector_momentum(market, day))
    return base, score, tilt(base, score, limit)
