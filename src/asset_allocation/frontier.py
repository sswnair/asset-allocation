"""The efficient frontier with limits on every asset, solved exactly.

Mean-variance optimization (Markowitz, 1952) looks for the weights with the
lowest variance for each expected return. With limits, each asset at the
answer sits at its lower limit, at its upper limit, or somewhere between
("free"). With n assets that makes 3^n patterns. Fix one pattern and the
problem has no inequalities left, so the weights have a closed form:

    w(k) = a + k b

where k is the investor's risk tolerance, 1 / risk aversion: a is the
pattern's minimum variance mix and b the direction that adds return most
cheaply. Two facts make the rest easy: b' C a = 0 and b' C b = b' mu, for
the covariance matrix C and expected returns mu.

`Frontier` works out a and b for every pattern once. Each question
(lowest risk, highest Sharpe ratio, a target return) then gives a k for
every pattern, and the best of the mixes that respect the limits is the
answer. No starting point and no tolerance is involved, so the same inputs
always give the same weights. It is meant for up to about eight assets.

CFA: Level I, Portfolio Management, and Level III, Asset Allocation.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations, product

import numpy as np
from scipy.optimize import linprog, minimize

EPS = 1e-9


@lru_cache(maxsize=None)
def _patterns(n: int):
    """For every set of free assets: their indices, the other indices, and
    every way to put the others at a limit (0 lower, 1 upper)."""
    out = []
    for size in range(n + 1):
        for free in combinations(range(n), size):
            fixed = tuple(i for i in range(n) if i not in free)
            sides = np.array(list(product((0, 1), repeat=len(fixed))), dtype=float).reshape(2 ** len(fixed), len(fixed))
            out.append((np.array(free, dtype=int), np.array(fixed, dtype=int), sides))
    return out


class Frontier:
    """Mixes of assets that sum to one within [lower, upper].

    expected and cov are the assets' expected returns and covariance matrix
    on the same time scale."""

    def __init__(self, expected, cov, lower, upper):
        self.mu = np.asarray(expected, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        self.lower, self.upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        n = self.mu.size
        if self.lower.sum() > 1 + EPS or self.upper.sum() < 1 - EPS or (self.lower > self.upper + EPS).any():
            raise ValueError("no mix fits the limits")
        a_all, b_all, kind = [], [], []
        for free, fixed, sides in _patterns(n):
            held = self.lower[fixed] + sides * (self.upper[fixed] - self.lower[fixed])
            left = 1.0 - held.sum(axis=1)
            a = np.zeros((len(sides), n))
            b = np.zeros((len(sides), n))
            a[:, fixed] = held
            if free.size:
                inverse = np.linalg.inv(self.cov[np.ix_(free, free)])
                ones = inverse.sum(axis=1)
                total = ones.sum()
                pull = held @ self.cov[np.ix_(fixed, free)]
                level = (left + pull @ ones) / total
                a[:, free] = level[:, None] * ones - pull @ inverse
                b[:, free] = inverse @ self.mu[free] - (ones @ self.mu[free]) / total * ones
            a_all.append(a)
            b_all.append(b)
            kind.append(np.full(len(sides), free.size))
        self.a, self.b, self.free = np.vstack(a_all), np.vstack(b_all), np.concatenate(kind)
        self.a_var = np.einsum("ij,jk,ik->i", self.a, self.cov, self.a)
        self.a_ret = self.a @ self.mu
        self.b_ret = self.b @ self.mu  # equals b' C b

    # -- helpers -------------------------------------------------------------

    def _fits(self, w: np.ndarray) -> np.ndarray:
        return (
            (np.abs(w.sum(axis=1) - 1) < 1e-7)
            & (w >= self.lower - 1e-9).all(axis=1)
            & (w <= self.upper + 1e-9).all(axis=1)
        )

    def _pick(self, k: np.ndarray, score) -> np.ndarray:
        """The mix a + k b with the best score among those within the limits."""
        w = self.a + np.where(np.isfinite(k), k, 0.0)[:, None] * self.b
        ok = np.isfinite(k) & (k >= -EPS) & self._fits(w)
        if not ok.any():
            raise ValueError("no mix fits")
        w = np.clip(w[ok], self.lower, self.upper)
        return w[int(np.argmax(score(w)))]

    def expected(self, w) -> float:
        return float(np.dot(w, self.mu))

    def sigma(self, w) -> float:
        return float(np.sqrt(np.dot(w, self.cov @ w)))

    # -- questions -----------------------------------------------------------

    def lowest_risk(self) -> np.ndarray:
        """The global minimum variance mix."""
        return self._pick(np.zeros(len(self.a)), lambda w: -np.einsum("ij,jk,ik->i", w, self.cov, w))

    def highest_return(self) -> np.ndarray:
        """Fill the assets with the highest expected return first, up to their
        limits. On a tie, the less volatile asset goes first."""
        w = self.lower.copy()
        left = 1.0 - w.sum()
        for i in np.lexsort((np.diag(self.cov), -np.round(self.mu, 12))):
            add = min(left, self.upper[i] - w[i])
            w[i] += add
            left -= add
        return w

    def best_utility(self, risk_aversion: float) -> np.ndarray:
        """The mix with the highest E(R) - 0.5 x A x variance. A of zero is the
        highest return mix."""
        if risk_aversion <= 0:
            return self.highest_return()
        k = np.full(len(self.a), 1.0 / risk_aversion)
        return self._pick(k, lambda w: w @ self.mu - 0.5 * risk_aversion * np.einsum("ij,jk,ik->i", w, self.cov, w))

    def best_sharpe(self, risk_free: float) -> np.ndarray:
        """The tangency portfolio: the highest (E(R) - risk-free) / volatility.
        Within a pattern it is at k = var(a) / (E(a) - risk-free). If no mix
        is expected to beat Treasury bills the ratio has no useful maximum,
        and the lowest risk mix is returned."""
        if self.expected(self.highest_return()) <= risk_free:
            return self.lowest_risk()
        gap = self.a_ret - risk_free
        k = np.where(gap > EPS, self.a_var / np.where(gap > EPS, gap, 1.0), np.nan)
        k = np.where(self.free <= 1, 0.0, k)
        return self._pick(k, lambda w: (w @ self.mu - risk_free) / np.sqrt(np.einsum("ij,jk,ik->i", w, self.cov, w)))

    def for_return(self, target: float) -> np.ndarray:
        """The least risky mix expected to earn at least `target`. Above what
        the limits allow, the highest return mix."""
        low, high = self.lowest_risk(), self.highest_return()
        if target <= self.expected(low):
            return low
        if target >= self.expected(high):
            return high
        k = np.where(
            self.b_ret > EPS**2, (target - self.a_ret) / np.where(self.b_ret > EPS**2, self.b_ret, 1.0), np.nan
        )
        k = np.where(np.abs(self.a_ret - target) < 1e-12, 0.0, k)
        return self._pick(
            k, lambda w: np.where(w @ self.mu >= target - 1e-9, -np.einsum("ij,jk,ik->i", w, self.cov, w), -np.inf)
        )

    def for_risk(self, target: float) -> np.ndarray:
        """The highest return mix with volatility no higher than `target`.
        Below what the limits allow, the lowest risk mix."""
        low, high = self.lowest_risk(), self.highest_return()
        if target <= self.sigma(low):
            return low
        if target >= self.sigma(high):
            return high
        room = target**2 - self.a_var
        k = np.where(
            (room >= 0) & (self.b_ret > EPS**2),
            np.sqrt(np.maximum(room, 0) / np.where(self.b_ret > EPS**2, self.b_ret, 1.0)),
            np.nan,
        )
        return self._pick(
            k, lambda w: np.where(np.einsum("ij,jk,ik->i", w, self.cov, w) <= target**2 + 1e-12, w @ self.mu, -np.inf)
        )

    def best_treynor(self, betas, risk_free: float) -> np.ndarray:
        """The highest (E(R) - risk-free) / beta. A ratio of two straight lines
        is highest at a corner, so only mixes with at most one free asset
        are compared. Mixes with a beta of zero or less are left out, since
        the ratio means nothing there."""
        if self.expected(self.highest_return()) <= risk_free:
            return self.lowest_risk()
        b = np.asarray(betas, dtype=float)
        k = np.where(self.free <= 1, 0.0, np.nan)

        def score(w):
            market = w @ b
            return np.where(market > 1e-6, (w @ self.mu - risk_free) / np.where(market > 1e-6, market, 1.0), -np.inf)

        return self._pick(k, score)

    def curve(self, points: int = 60) -> np.ndarray:
        """Mixes from the lowest risk to the highest return, evenly spaced in
        expected return: the efficient frontier."""
        low, high = self.lowest_risk(), self.highest_return()
        targets = np.linspace(self.expected(low), self.expected(high), points)
        return np.array([low, *(self.for_return(t) for t in targets[1:-1]), high])


# ---------------------------------------------------------------------------
# Goals that need more than a mean and a variance
# ---------------------------------------------------------------------------


def risk_parity(cov) -> np.ndarray:
    """Equal risk contributions: weight x covariance with the portfolio is the
    same for every asset, variance / n. Solved as the minimum of
    0.5 w'Cw - (1/n) sum of ln(w), then scaled to one (Spinu, 2013). It uses
    no expected returns and no limits. CFA: Level III, Asset Allocation."""
    c = np.asarray(cov, dtype=float)
    n = len(c)
    w = 1.0 / np.sqrt(np.diag(c)) / np.sqrt(n)
    for _ in range(200):
        gradient = c @ w - 1.0 / (n * w)
        step = np.linalg.solve(c + np.diag(1.0 / (n * w**2)), gradient)
        size = 1.0
        while (w - size * step <= 0).any():
            size *= 0.5
        w = w - size * step
        if np.abs(step).max() < 1e-14:
            break
    return w / w.sum()


def lowest_cvar(scenarios, lower, upper, confidence: float = 0.95) -> np.ndarray:
    """The mix with the smallest average loss in the worst (1 - confidence)
    share of the scenarios (one row each, one column per asset). Rockafellar
    and Uryasev (2000) turn it into a linear program: minimize
    v + mean(max(loss - v, 0)) / (1 - confidence) over the weights and v."""
    x = np.asarray(scenarios, dtype=float)
    t, n = x.shape
    cost = np.concatenate([np.zeros(n), [1.0], np.full(t, 1.0 / (t * (1.0 - confidence)))])
    rows = np.hstack([-x, -np.ones((t, 1)), -np.eye(t)])
    bounds = [*zip(np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)), (None, None), *[(0, None)] * t]
    total = np.concatenate([np.ones(n), np.zeros(t + 1)])[None, :]
    answer = linprog(cost, A_ub=rows, b_ub=np.zeros(t), A_eq=total, b_eq=[1.0], bounds=bounds, method="highs")
    if answer.status != 0:
        raise ValueError(f"the linear program failed: {answer.message}")
    return np.clip(answer.x[:n], lower, upper)


def best_sortino(excess, lower, upper, start) -> np.ndarray:
    """The mix with the highest mean / downside deviation. `excess` holds
    returns above the target, one row per scenario. The ratio has a single
    peak when some mix has a positive mean, so one search from `start`
    finds it. If no mix does, the one with the smallest downside deviation
    is returned."""
    e = np.asarray(excess, dtype=float)
    mean, low, high = e.mean(axis=0), np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    best_mean = Frontier(mean, np.eye(len(mean)), low, high).highest_return()
    chase_ratio = float(best_mean @ mean) > 0

    def downside(w):
        below = np.minimum(e @ w, 0.0)
        d = float(np.sqrt(np.mean(below**2)))
        return d, (below @ e) / len(e) / max(d, 1e-12)

    def objective(w):
        d, slope = downside(w)
        if not chase_ratio:
            return d * 100, slope * 100
        gain = float(w @ mean)
        return -gain / d, -(mean / d - gain * slope / d**2)

    x0 = np.asarray(start, dtype=float)
    if chase_ratio and x0 @ mean <= 0:
        x0 = best_mean
    found = minimize(
        objective,
        x0,
        jac=True,
        method="SLSQP",
        bounds=list(zip(low, high)),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(found.x, low, high)
    return w / w.sum()


def resampled(
    expected, cov, lower, upper, risk_free: float, years: int, draws: int = 500, seed: int = 20261222
) -> np.ndarray:
    """The average of the best Sharpe mixes from many plausible sets of
    inputs. Each draw simulates `years` annual returns from the
    assumptions, estimates means and covariances from them and optimizes
    again (Michaud, 1998). Averaging gives steadier, more spread out weights
    than one optimization. CFA: Level III, Asset Allocation."""
    mu, c = np.asarray(expected, dtype=float), np.asarray(cov, dtype=float)
    rng = np.random.default_rng(seed)
    root = np.linalg.cholesky(c)
    total = np.zeros(mu.size)
    for _ in range(draws):
        sample = mu + rng.standard_normal((years, mu.size)) @ root.T
        total += Frontier(sample.mean(axis=0), np.cov(sample, rowvar=False), lower, upper).best_sharpe(risk_free)
    return total / draws
