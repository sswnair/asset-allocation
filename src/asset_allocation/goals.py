"""Matching a portfolio to what an investor needs."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def required_return(start: float, goal: float, years: float) -> float:
    """(goal / start)^(1 / years) - 1: the return a year that turns what the
    investor has into what the investor needs. CFA: Level I, Quantitative
    Methods."""
    return (goal / start) ** (1.0 / years) - 1.0


def lowest_likely_return(expected: float, sigma: float, years: float, probability: float) -> float:
    """expected - z x sigma / sqrt(years): the return a year that the
    portfolio beats with the probability asked for. A goals-based investor
    picks the portfolio with the highest figure for the goal's horizon and
    required probability. The longer the horizon, the less volatility
    matters. CFA: Level III, Asset Allocation (goals-based)."""
    return float(expected - norm.ppf(probability) * sigma / np.sqrt(years))


def chance_of_return(expected: float, sigma: float, years: float, target: float) -> float:
    """The probability that the compound return over `years` is at least
    `target` a year, when log returns are normal. `expected` is arithmetic;
    the log mean is ln(1 + expected) less half the log variance."""
    log_var = np.log1p((sigma / (1.0 + expected)) ** 2)
    log_mean = np.log1p(expected) - log_var / 2.0
    return float(norm.sf((np.log1p(target) - log_mean) * np.sqrt(years) / np.sqrt(log_var)))


def simulate_wealth(
    scenarios, weights, years: int, paths: int = 5000, block: int = 12, seed: int = 20261222
) -> np.ndarray:
    """Monte Carlo growth of 1, one row per path and one column per year from
    0. Months are drawn from the scenarios (one row per month, one column
    per asset) in blocks of a year, so losses that came together stay
    together, and the mix is rebalanced monthly. CFA: Level III, Asset
    Allocation."""
    x = np.asarray(scenarios, dtype=float) @ np.asarray(weights, dtype=float)
    rng = np.random.default_rng(seed)
    blocks = int(np.ceil(years * 12 / block))
    starts = rng.integers(0, x.size, size=(paths, blocks))
    index = (starts[:, :, None] + np.arange(block)) % x.size
    months = x[index.reshape(paths, -1)[:, : years * 12]]
    growth = np.cumprod(1.0 + months, axis=1)[:, 11::12]
    return np.hstack([np.ones((paths, 1)), growth])


def age_rule(age: float, base: float = 120.0) -> float:
    """(120 - age)% in equities, a rule of thumb for savers. CFA: Level III,
    Asset Allocation (heuristics)."""
    return float(np.clip((base - age) / 100.0, 0.0, 1.0))
