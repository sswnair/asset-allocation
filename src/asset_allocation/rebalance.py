"""When to trade back to the targets: by the calendar or by the range.

A calendar rule trades on fixed dates whatever has happened. A range rule
trades only when an asset class has drifted too far. CFA: Level III, Asset
Allocation (rebalancing).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .engine import Plan
from .market import collapse, expand
from .policy import Policy


def calendar(targets: np.ndarray, days: set[int]) -> Plan:
    """Back to the fund targets on each of the given days."""
    return lambda t, held, value: targets if t in days else None


def never() -> Plan:
    """Buy and hold."""
    return lambda t, held, value: None


def by_range(policy: Policy, mix, share: float = 1.0, halfway: bool = False) -> Plan:
    """Trades on any day when an asset class is outside `share` of the policy's
    limits, back to the targets, or only halfway back when asked."""
    room = share * np.maximum(policy.high - policy.target, policy.target - policy.low)

    def plan(t, held, value):
        now = collapse(held)
        if (np.abs(now - policy.target) > room + 1e-12).any():
            goal = (now + policy.target) / 2 if halfway else policy.target
            return expand(goal, mix)
        return None

    return plan


def norway(policy: Policy, mix, month_ends: set[int], points: float = 0.02) -> Plan:
    """The rule in the mandate of Norway's Government Pension Fund Global: when
    the equity share is more than two percentage points from its target on
    the last trading day of a month, trade back to the target."""

    def plan(t, held, value):
        if t in month_ends and abs(collapse(held)[0] - policy.target[0]) > points:
            return expand(policy.target, mix)
        return None

    return plan


def corridor(
    target: float, sigma: float, rest_sigma: float, correlation: float, cost: float, risk_aversion: float
) -> float:
    """How far one asset class should drift before a trade pays for itself.

    Drifting by d costs an investor 0.5 x A x d^2 x v, where v is the
    variance of the class against the rest of the portfolio, and trading
    back costs c x d on each side. The two are equal at d = 4c / (A v). The
    formula has the properties the CFA curriculum lists: the corridor is
    wider when trading costs more, when the investor minds risk less, and
    when the class moves with the rest of the portfolio; it is narrower when
    the class or the rest is more volatile. The result is capped at the
    target itself."""
    gap = sigma**2 + rest_sigma**2 - 2.0 * correlation * sigma * rest_sigma
    return float(min(4.0 * cost / (risk_aversion * gap), target))


def spacing(ends: np.ndarray, first: int, every: int) -> set[int]:
    """Every nth month end from the first one on."""
    later = ends[ends >= first]
    return set(later[::every].tolist())


Rule = Callable[[], Plan]
