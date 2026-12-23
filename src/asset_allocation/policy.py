"""The trust's policy: targets, limits, bond benchmark and the board's
long-run assumptions, read from data/calpers.

The California Employers' Retiree Benefit Trust (CERBT) lets public
employers set money aside for retiree health care. CalPERS runs it, and
offers three strategies with published targets and limits. Every figure in
data/calpers carries the document and page it came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .theory import arithmetic_from_geometric

CLASSES = ("Equities", "Bonds", "TIPS", "REITs", "Commodities", "Cash")
RISKY = CLASSES[:5]
SEGMENTS = ("Long Treasuries", "Mortgage bonds", "Investment grade corporates", "High yield", "Sovereigns")
HORIZONS = (5, 20)


@dataclass(frozen=True)
class Policy:
    """Targets and limits for the six asset classes, in CLASSES order."""

    name: str
    target: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def breaches(self, weights) -> np.ndarray:
        """True for each class outside its limits."""
        w = np.asarray(weights, dtype=float)
        return (w < self.low - 1e-9) | (w > self.high + 1e-9)


def policies(data: Path, on: str | pd.Timestamp) -> dict[int, Policy]:
    """The three strategies as they stood on a date."""
    table = pd.read_csv(data / "calpers" / "policy.csv", parse_dates=["effective"])
    table = table[table["effective"] <= pd.Timestamp(on)]
    table = table[table["effective"] == table["effective"].max()]
    out = {}
    for number, rows in table.groupby("strategy"):
        rows = rows.set_index("asset_class").loc[list(CLASSES)]
        target = rows["target"].to_numpy(dtype=float)
        if abs(target.sum() - 1) > 1e-9:
            raise ValueError(f"Strategy {number}'s targets add up to {target.sum():.4f}")
        out[int(number)] = Policy(
            f"CERBT Strategy {number}",
            target,
            np.maximum(target - rows["below"].to_numpy(dtype=float), 0.0),
            target + rows["above"].to_numpy(dtype=float),
        )
    return out


def bond_mix(data: Path, on: str | pd.Timestamp) -> np.ndarray:
    """The weights of the five parts of the bond benchmark on a date, in
    SEGMENTS order."""
    table = pd.read_csv(data / "calpers" / "bond_index.csv", parse_dates=["effective"])
    table = table[table["effective"] <= pd.Timestamp(on)]
    table = table[table["effective"] == table["effective"].max()]
    mix = table.set_index("segment")["weight"].loc[list(SEGMENTS)].to_numpy(dtype=float)
    if abs(mix.sum() - 1) > 1e-9:
        raise ValueError("the bond benchmark's weights do not add up to one")
    return mix


def changes(data: Path) -> list[pd.Timestamp]:
    """The dates on which the targets changed."""
    table = pd.read_csv(data / "calpers" / "policy.csv", parse_dates=["effective"])
    return sorted(table["effective"].unique())


def study_limits(data: Path) -> tuple[np.ndarray, np.ndarray]:
    """The limits CalPERS' staff used to look for candidate mixes in the 2026
    study, for the five risky classes: much wider than the policy's."""
    table = pd.read_csv(data / "calpers" / "study_limits.csv").set_index("asset_class").loc[list(RISKY)]
    return table["low"].to_numpy(dtype=float), table["high"].to_numpy(dtype=float)


@dataclass(frozen=True)
class Assumptions:
    """The board's long-run view: compound returns a year for each class over 5
    and 20 years, and the covariance of annual returns."""

    as_of: pd.Timestamp
    compound: dict[int, np.ndarray]
    cov: np.ndarray

    @property
    def volatility(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    def average(self, compound) -> np.ndarray:
        """Compound returns turned into arithmetic means, which is what
        portfolio math needs."""
        return arithmetic_from_geometric(np.asarray(compound, dtype=float), self.volatility)


def assumptions(data: Path, as_of: str | None = None) -> Assumptions:
    """One set of the assumptions in the June 2026 study, the latest by
    default.

    CalPERS publishes no correlations for its bond benchmark, but it does for
    the benchmark's five parts, so the bond row is built from them with the
    benchmark's weights."""
    table = pd.read_csv(data / "calpers" / "assumptions.csv", parse_dates=["as_of"])
    when = pd.Timestamp(as_of) if as_of else table["as_of"].max()
    table = table[table["as_of"] == when].set_index("asset")
    if table.empty:
        raise ValueError(f"no assumptions as of {when:%Y-%m-%d}")
    correlation = pd.read_csv(data / "calpers" / "correlations.csv", index_col="asset")
    names = list(correlation.index)
    sigma = table["volatility"].loc[names].to_numpy(dtype=float)
    cov = np.outer(sigma, sigma) * correlation[names].to_numpy(dtype=float)
    parts = np.zeros((len(CLASSES), len(names)))
    mix = bond_mix(data, when)
    for i, name in enumerate(CLASSES):
        if name == "Bonds":
            for segment, weight in zip(SEGMENTS, mix):
                parts[i, names.index(segment)] = weight
        else:
            parts[i, names.index(name)] = 1.0
    compound = {h: table[f"return_{h}y"].loc[list(CLASSES)].to_numpy(dtype=float) for h in HORIZONS}
    return Assumptions(when, compound, parts @ cov @ parts.T)


def study_mixes(data: Path) -> pd.DataFrame:
    """The candidate mixes in the 2026 study with the volatility and net
    return CalPERS published for each."""
    return pd.read_csv(data / "calpers" / "study_mixes.csv").set_index("mix")


def published_returns(data: Path) -> pd.DataFrame:
    """Returns CalPERS has published for the strategies and for each asset
    class's benchmark."""
    return pd.read_csv(data / "calpers" / "published_returns.csv", parse_dates=["as_of"])


def holdings(data: Path) -> tuple[pd.Timestamp, np.ndarray]:
    """What Strategy 1 held on the last published date, in millions of
    dollars."""
    table = pd.read_csv(data / "calpers" / "holdings.csv", parse_dates=["as_of"])
    last = table["as_of"].max()
    return last, table[table["as_of"] == last].set_index("asset_class")["value_usd_m"].loc[list(CLASSES)].to_numpy(
        dtype=float
    )


def size(data: Path) -> tuple[pd.Timestamp, float]:
    """Strategy 1's assets in dollars, and the date of the figure."""
    row = pd.read_csv(data / "calpers" / "size.csv", parse_dates=["as_of"]).set_index("strategy").loc[1]
    return row["as_of"], float(row["assets_usd"])
