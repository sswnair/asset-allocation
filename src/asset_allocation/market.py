"""Market data in the shape the strategies need: daily total returns of the
funds and of the six asset classes, and the Treasury bill rate."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .policy import CLASSES, SEGMENTS
from .returns import tbill_return

# One index fund for each part of the policy. Each one tracks the trust's own
# benchmark or the closest index with a fund that goes back to 2008.
EQUITY_FUND = "VT"
BOND_FUNDS = {
    "Long Treasuries": "TLT",
    "Mortgage bonds": "MBB",
    "Investment grade corporates": "LQD",
    "High yield": "HYG",
    "Sovereigns": "EMB",
}
OTHER_FUNDS = {"TIPS": "TIP", "REITs": "RWO", "Commodities": "GSG", "Cash": "BIL"}
SECTOR_FUNDS = {
    "Technology": "IXN",
    "Financials": "IXG",
    "Health care": "IXJ",
    "Industrials": "EXI",
    "Consumer discretionary": "RXI",
    "Communication": "IXP",
    "Consumer staples": "KXI",
    "Energy": "IXC",
    "Materials": "MXI",
    "Utilities": "JXI",
}
CORE = (EQUITY_FUND, *(BOND_FUNDS[s] for s in SEGMENTS), *OTHER_FUNDS.values())
ALL = (*CORE, *SECTOR_FUNDS.values())
TRADING_DAYS = 252


def mix_returns(returns: pd.DataFrame, weights) -> pd.Series:
    """Daily returns of a mix that goes back to its weights at every month end
    and drifts in between, the way benchmarks are put together."""
    w = np.asarray(weights, dtype=float)
    month = returns.index.to_period("M")
    grown = (1.0 + returns).groupby(month).cumprod()
    value = pd.Series(grown.to_numpy() @ w / w.sum(), index=returns.index)
    before = value.groupby(month).shift(1).fillna(1.0)
    return value / before - 1.0


@dataclass
class Market:
    """funds: daily total returns, one column per fund in ALL.
    bills: the 3-month Treasury bill rate on each day, bank discount basis.
    mix: the weights of the five bond funds."""

    funds: pd.DataFrame
    bills: pd.Series
    mix: np.ndarray
    classes: pd.DataFrame = field(init=False)
    cash: pd.Series = field(init=False)

    def __post_init__(self):
        missing = [f for f in ALL if f not in self.funds]
        if missing:
            raise ValueError(f"no returns for {', '.join(missing)}")
        self.funds = self.funds.loc[:, list(ALL)]
        if self.funds.isna().any().any():
            raise ValueError("there are gaps in the fund returns")
        self.bills = self.bills.reindex(self.funds.index).ffill()
        if self.bills.isna().any():
            raise ValueError("the Treasury bill rate starts after the funds")
        columns = {
            "Equities": self.funds[EQUITY_FUND],
            "Bonds": mix_returns(self.funds[list(BOND_FUNDS.values())], self.mix),
        }
        columns.update({name: self.funds[fund] for name, fund in OTHER_FUNDS.items()})
        self.classes = pd.DataFrame(columns)[list(CLASSES)]
        days = self.funds.index.to_series().diff().dt.days.fillna(1.0)
        quoted = self.bills.shift(1).fillna(self.bills.iloc[0])
        self.cash = pd.Series([tbill_return(rate, held) for rate, held in zip(quoted, days)], index=self.funds.index)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.funds.index

    def month_ends(self) -> np.ndarray:
        """Positions of the last trading day of every finished month. The last
        day of data only counts when the next weekday is in another month."""
        d = self.dates
        months = d.to_period("M")
        last = np.flatnonzero(months[:-1] != months[1:])
        if (d[-1] + pd.offsets.BDay(1)).to_period("M") != months[-1]:
            last = np.append(last, len(d) - 1)
        return last


# -- between class weights and fund weights ----------------------------------


def expand(weights, mix, sectors=None) -> np.ndarray:
    """Six class weights turned into weights for every fund. Equities go into
    the world fund, or into the sector funds when their split is given."""
    w = np.asarray(weights, dtype=float)
    out = np.zeros(len(ALL))
    if sectors is None:
        out[0] = w[0]
    else:
        out[len(CORE) :] = w[0] * np.asarray(sectors, dtype=float)
    out[1 : 1 + len(SEGMENTS)] = w[1] * np.asarray(mix, dtype=float)
    out[1 + len(SEGMENTS) : len(CORE)] = w[2:]
    return out


def _membership() -> np.ndarray:
    m = np.zeros((len(CLASSES), len(ALL)))
    m[0, 0] = 1.0
    m[0, len(CORE) :] = 1.0
    m[1, 1 : 1 + len(SEGMENTS)] = 1.0
    for i in range(len(OTHER_FUNDS)):
        m[2 + i, 1 + len(SEGMENTS) + i] = 1.0
    return m


MEMBERSHIP = _membership()


def collapse(fund_weights) -> np.ndarray:
    """Fund weights added up by asset class."""
    return MEMBERSHIP @ np.asarray(fund_weights, dtype=float)
