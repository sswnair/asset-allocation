"""How numbers, dates and names are written in the report."""

from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from .market import BOND_FUNDS, EQUITY_FUND, OTHER_FUNDS, SECTOR_FUNDS

FUND_NAMES = {
    EQUITY_FUND: "World equities",
    **{fund: name for name, fund in BOND_FUNDS.items()},
    "TIP": "Inflation-linked Treasuries (TIPS)",
    "RWO": "World real estate (REITs)",
    "GSG": "Commodities",
    "BIL": "Treasury bills, 1 to 3 months",
    **{fund: f"World {name.lower()}" for name, fund in SECTOR_FUNDS.items()},
}
KIND_NAMES = {
    "Policy": "Strategic, policy",
    "Long-term": "Strategic, long-term",
    "Adaptive": "Dynamic, adaptive",
    "Tactical": "Tactical",
    "Dynamic": "Dynamic, risk control",
    "Leader": "Leader",
}
assert set(OTHER_FUNDS.values()) <= set(FUND_NAMES)


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def number(x, digits: int = 2, sign: bool = False) -> str:
    if not finite(x):
        return "n/a"
    value = round(float(x), digits) + 0.0
    return f"{value:{'+' if sign and value else ''},.{digits}f}"


def pct(x, digits: int = 1, sign: bool = False) -> str:
    return f"{number(float(x) * 100, digits, sign)}%" if finite(x) else "n/a"


def points(x, digits: int = 1, sign: bool = False) -> str:
    """A difference between two percentages, in percentage points."""
    return number(float(x) * 100, digits, sign) if finite(x) else "n/a"


def points_word(x, digits: int = 1) -> str:
    text = points(x, digits)
    return f"{text} point" if text in ("1", "1.0") else f"{text} points"


def money(x, digits: int = 2) -> str:
    return f"${float(x):,.{digits}f}" if finite(x) else "n/a"


def billions(x, digits: int = 1) -> str:
    return f"${float(x) / 1e9:,.{digits}f}bn" if finite(x) else "n/a"


FORMATS = {
    "pct": lambda x: pct(x),
    "pct0": lambda x: pct(x, 0),
    "spct": lambda x: pct(x, 1, True),
    "num": lambda x: number(x),
    "snum": lambda x: number(x, 2, True),
    "money": lambda x: money(x),
    "int": lambda x: number(x, 0),
}


def day(when) -> str:
    t = pd.Timestamp(when)
    return f"{t:%B} {t.day}, {t.year}"


def month(when) -> str:
    return pd.Period(when, freq="M").strftime("%B %Y")


def listed(items) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}" if items else ""


WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")


def count(n: int) -> str:
    return WORDS[n] if 0 <= n < len(WORDS) else str(n)


def label(approach) -> str:
    """An approach's name, with its family when two families share the goal."""
    return f"{approach.name} ({approach.kind.lower()})" if approach.kind in ("Long-term", "Adaptive") else approach.name


def the(name: str) -> str:
    """An approach's name after 'from' or 'of'."""
    return f"the {name}" if name in ("60/40 mix", "Leader", "Risk ladder") else name


def lower(name: str) -> str:
    """A name in the middle of a sentence."""
    return name if name in ("TIPS", "REITs") else name.lower().replace("treasur", "Treasur")


def mix(weights, names, digits: int = 0) -> str:
    """'49% equities, 23% bonds and 28% TIPS', leaving out zeros."""
    return listed([f"{pct(w, digits)} {lower(n)}" for w, n in zip(weights, names) if round(w * 100, digits) > 0])


def moves(now, then, names, least: float = 0.01) -> str:
    """'+6 REITs, +1 TIPS, -8 equities': changes of at least `least`, in
    points, largest first within each direction. Empty when nothing moved."""
    change = [(a - b, n) for a, b, n in zip(now, then, names) if abs(a - b) >= least]
    return ", ".join(
        f"{points(d, 0, True)} {lower(n)}" for d, n in sorted(change, key=lambda x: (x[0] < 0, -abs(x[0])))
    )
