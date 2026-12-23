"""Dynamic allocation: rules that change the amount of risk as markets move.

The risk ladder moves between the trust's own three strategies to keep
expected volatility at the level the board accepted for Strategy 1. Portfolio
insurance keeps a floor under the portfolio by selling as it falls (Black and
Jones, 1987; Perold and Sharpe, 1988).
"""

from __future__ import annotations

import numpy as np

from .inputs import N
from .market import TRADING_DAYS, collapse, expand
from .policy import Policy

DECAY = 0.97  # RiskMetrics' setting for forecasts a month ahead
FLOOR = 0.80  # of the highest value so far
MULTIPLE = 5.0  # exposure per dollar of cushion
STEP = 0.05


def ewma_covariances(returns: np.ndarray, decay: float = DECAY, start: int = 60) -> np.ndarray:
    """The exponentially weighted covariance matrix after each day, annual:
    S[t] = decay x S[t - 1] + (1 - decay) x r[t] r[t]'. The first one is the
    average of the first `start` days."""
    x = np.asarray(returns, dtype=float)
    s = x[:start].T @ x[:start] / start
    out = np.empty((len(x), x.shape[1], x.shape[1]))
    for t, r in enumerate(x):
        s = decay * s + (1.0 - decay) * np.outer(r, r)
        out[t] = s
    return out * TRADING_DAYS


class Ladder:
    """Strategy 1 at the top (0), Strategy 2 (1), Strategy 3 (2), and from
    there toward Treasury bills (3).

    Each day it finds the highest step whose expected volatility is within
    the target, and trades when any asset class is further from that mix
    than the trust's own limits allow."""

    def __init__(self, covariances: np.ndarray, strategies: dict[int, Policy], target: float, mix):
        self.cov, self.target, self.mix = covariances, target, np.asarray(mix)
        self.rungs = np.array([strategies[1].target, strategies[2].target, strategies[3].target, np.eye(N + 1)[N]])
        self.room = strategies[1].high - strategies[1].target
        self.steps = np.arange(0.0, 3.0 + STEP / 2, STEP)
        self.mixes = np.array([self.at(x) for x in self.steps])

    def at(self, position: float) -> np.ndarray:
        """Class weights at a position on the ladder."""
        i = min(int(position), 2)
        part = position - i
        return (1.0 - part) * self.rungs[i] + part * self.rungs[i + 1]

    def volatility(self, weights, day: int) -> float:
        return float(np.sqrt(weights @ self.cov[day] @ weights))

    def position(self, day: int) -> float:
        sigma = np.sqrt(np.einsum("ij,jk,ik->i", self.mixes, self.cov[day], self.mixes))
        within = np.flatnonzero(sigma <= self.target)
        return float(self.steps[within[0]]) if within.size else 3.0

    def weights(self, day: int) -> np.ndarray:
        return self.at(self.position(day))

    def plan(self, day: int, held: np.ndarray, value: float) -> np.ndarray | None:
        goal = self.weights(day)
        if (np.abs(collapse(held) - goal) > self.room + 1e-9).any():
            return expand(goal, self.mix)
        return None


class Insurance:
    """Exposure to Strategy 1 = multiple x (value - floor) / value, at most
    all of it, with the rest in Treasury bills. The floor is 80% of the
    highest value so far, so it rises with the portfolio and never falls.
    A multiple of 5 holds the floor through any drop of less than 1 / 5
    between trades."""

    def __init__(self, policy: Policy, mix, floor: float = FLOOR, multiple: float = MULTIPLE, step: float = STEP):
        self.policy, self.mix, self.floor, self.multiple, self.step = policy, np.asarray(mix), floor, multiple, step
        self.peak = 1.0

    def exposure(self, value: float, peak: float) -> float:
        return float(np.clip(self.multiple * (value - self.floor * peak) / value, 0.0, 1.0))

    def weights(self, exposure: float) -> np.ndarray:
        w = exposure * self.policy.target
        w[N] += 1.0 - exposure
        return w

    def plan(self, day: int, held: np.ndarray, value: float) -> np.ndarray | None:
        self.peak = max(self.peak, value)
        goal = self.exposure(value, self.peak)
        now = 1.0 - collapse(held)[N]
        drift = (
            np.abs(collapse(held)[:N] - now * self.policy.target[:N]) > self.policy.high[:N] - self.policy.target[:N]
        ).any()
        if abs(goal - now) > self.step or drift:
            return expand(self.weights(goal), self.mix)
        return None
