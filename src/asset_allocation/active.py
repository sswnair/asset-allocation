"""Active management: value added, active share and the fundamental law."""

from __future__ import annotations

import numpy as np


def value_added(weights, benchmark, returns) -> float:
    """Sum of (weight - benchmark weight) x return. The active weights sum to
    zero, so only the differences between returns matter. CFA: Level II,
    Portfolio Management."""
    return float(np.dot(np.asarray(weights, dtype=float) - np.asarray(benchmark, dtype=float), returns))


def active_share(weights, benchmark) -> float:
    """Half the sum of absolute weight differences: 0 for a copy of the
    benchmark, 1 for a portfolio with nothing in common (Cremers and
    Petajisto, 2009). CFA: Level III, Portfolio Construction."""
    return float(np.abs(np.asarray(weights, dtype=float) - np.asarray(benchmark, dtype=float)).sum() / 2.0)


def forecast_return(skill: float, sigma: float, score: float) -> float:
    """Skill x volatility x score: how large an active return a signal is
    worth (Grinold, 1994). Skill is the information coefficient, the
    expected correlation between forecast and outcome, and the score is the
    signal in standard deviations. CFA: Level II, Portfolio Management."""
    return skill * sigma * score


def information_coefficient(forecasts, outcomes) -> float:
    """The correlation between forecast and realized active returns. CFA:
    Level II, Portfolio Management."""
    return float(np.corrcoef(np.asarray(forecasts, dtype=float), np.asarray(outcomes, dtype=float))[0, 1])


def transfer_coefficient(active_weights, forecasts, sigmas) -> float:
    """The correlation between risk-weighted active weights (dw x sigma) and
    risk-weighted forecasts (forecast / sigma): 1 when nothing stops the
    manager from acting on the forecasts. CFA: Level II, Portfolio
    Management."""
    w, f, s = (np.asarray(v, dtype=float) for v in (active_weights, forecasts, sigmas))
    return float(np.corrcoef(w * s, f / s)[0, 1])


def fundamental_law(skill: float, breadth: float, transfer: float = 1.0) -> float:
    """Expected information ratio = transfer coefficient x information
    coefficient x sqrt(breadth), with breadth the number of independent
    decisions a year (Grinold, 1989; Clarke, de Silva and Thorley, 2002).
    CFA: Level II, Portfolio Management."""
    return transfer * skill * float(np.sqrt(breadth))


def combined_sharpe(benchmark_sharpe: float, information_ratio: float) -> float:
    """sqrt(Sharpe of the benchmark^2 + information ratio^2): the best Sharpe
    ratio available by adding the active portfolio in the right amount.
    CFA: Level II, Portfolio Management."""
    return float(np.sqrt(benchmark_sharpe**2 + information_ratio**2))


def optimal_active_risk(information_ratio: float, benchmark_sharpe: float, benchmark_sigma: float) -> float:
    """(information ratio / benchmark Sharpe ratio) x benchmark volatility:
    the tracking error that reaches the combined Sharpe ratio. CFA: Level
    II, Portfolio Management."""
    return information_ratio / benchmark_sharpe * benchmark_sigma
