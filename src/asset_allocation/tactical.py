"""Tactical allocation: short-term moves away from the policy.

Two approaches. The tilts stay inside the trust's own limits: a momentum
signal becomes a view on each class's return, Black and Litterman's model
blends the views with the returns the policy itself implies, and the
optimizer moves as far as the limits allow. Trend following is blunter: an
asset class is held at its policy weight while it trades above its average
of the last ten months, and is swapped for Treasury bills when it does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .active import forecast_return
from .estimates import black_litterman, implied_returns
from .frontier import Frontier
from .inputs import MONTH, N, History, Inputs
from .policy import Policy

RISK_AVERSION = 2.5  # He and Litterman (1999): the world average investor
SKILL = 0.10  # the information coefficient assumed for the signal
YEAR = 12 * MONTH
TREND_MONTHS = 10  # Faber (2007)


def scores(signal) -> np.ndarray:
    """Standard scores across assets: distance from the average, in standard
    deviations, capped at two either way."""
    s = np.asarray(signal, dtype=float)
    spread = s.std(ddof=1)
    return np.zeros_like(s) if spread < 1e-12 else np.clip((s - s.mean()) / spread, -2.0, 2.0)


def momentum(history: History, day: int) -> np.ndarray:
    """Each risky class's return over the last twelve months, skipping the
    latest one, over its volatility. Skipping a month avoids the short-term
    reversal (Asness, Moskowitz and Pedersen, 2013)."""
    past = history.growth(day, YEAR, MONTH)[:N]
    x = history.classes[day - YEAR + 1 : day + 1, :N]
    return past / (x.std(axis=0, ddof=1) * np.sqrt(YEAR))


@dataclass(frozen=True)
class Tilt:
    """The steps from signal to weights, kept so the report can show them."""

    signal: np.ndarray
    score: np.ndarray
    implied: np.ndarray
    view: np.ndarray
    blended: np.ndarray
    weights: np.ndarray


def tilts(history: History, known: Inputs, policy: Policy, tau: float = 0.05) -> Tilt:
    """The tactical weights on a day.

    1. Implied returns: bills + 2.5 x covariance x policy weights.
    2. Views: implied return + skill x volatility x score, one per class.
    3. Black-Litterman blend. Each view is as uncertain as the implied
       return it is set against (He and Litterman, 1999), so the blend ends
       halfway between the two before correlations spread it.
    4. The best mix for the same risk aversion inside the policy's limits,
       with cash allowed up to its own limit."""
    cov = np.zeros((N + 1, N + 1))
    cov[:N, :N] = known.cov
    cov[N, N] = 1e-6
    signal = momentum(history, known.day)
    score = scores(signal)
    sigma = np.sqrt(np.diag(known.cov))
    implied = implied_returns(policy.target, cov, RISK_AVERSION, known.cash)
    view = implied[:N] + forecast_return(SKILL, sigma, score)
    picks = np.eye(N)
    blended = black_litterman(implied[:N], known.cov, picks, view, tau * np.diag(known.cov), tau)
    weights = Frontier(np.append(blended, known.cash), cov, policy.low, policy.high).best_utility(RISK_AVERSION)
    return Tilt(signal, score, implied[:N], view, blended, weights)


def trend(history: History, day: int, ends: np.ndarray, policy: Policy) -> tuple[np.ndarray, np.ndarray]:
    """Faber's rule. For each risky class, its value today over the average of
    the last ten month-end values (today's counts as the latest), less one,
    and the weights: the policy weight above the average, Treasury bills
    below it."""
    past = ends[ends < day][-(TREND_MONTHS - 1) :]
    values = np.exp(history.logs[np.append(past, day) + 1][:, :N])
    gap = values[-1] / values.mean(axis=0) - 1.0
    w = policy.target.copy()
    out = gap <= 0
    w[N] += w[:N][out].sum()
    w[:N][out] = 0.0
    return gap, w
