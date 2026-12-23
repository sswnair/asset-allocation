"""What drives a portfolio: factor exposures and return-based style."""

from __future__ import annotations

import numpy as np

from .frontier import Frontier
from .luck import regress


def style_weights(returns, funds) -> np.ndarray:
    """Return-based style analysis (Sharpe, 1992): the mix of funds, with no
    short positions and weights that sum to one, whose returns stay closest
    to the portfolio's. The variance of the gap is w'Gw, with G the
    covariance of (portfolio - fund), so it is a minimum variance problem.
    CFA: Level III, Performance Measurement."""
    r, f = np.asarray(returns, dtype=float), np.asarray(funds, dtype=float)
    gaps = r[:, None] - f
    n = f.shape[1]
    cov = np.cov(gaps, rowvar=False) + np.eye(n) * 1e-14
    return Frontier(np.zeros(n), cov, np.zeros(n), np.ones(n)).lowest_risk()


def factor_risk(returns, factors, lags: int = 4) -> dict:
    """Fits returns to factors and splits the variance into the part the
    factors explain, b' F b, and the specific part, the variance of the
    residuals. With active returns the parts are active factor risk and
    active specific risk. CFA: Level II, Portfolio Management (multifactor
    models)."""
    x = np.asarray(factors, dtype=float)
    fit = regress(returns, x, lags)
    cov = np.atleast_2d(np.cov(x, rowvar=False))
    explained = float(fit["betas"] @ cov @ fit["betas"])
    specific = float(np.var(fit["residuals"], ddof=1))
    by_factor = fit["betas"] * (cov @ fit["betas"])
    return {**fit, "factor_variance": explained, "specific_variance": specific, "by_factor": by_factor}


def macro_surprise_return(expected: float, sensitivities, surprises, specific: float = 0.0) -> float:
    """R = E(R) + b1 F1 + ... + bk Fk + e: a macroeconomic factor model, where
    each F is the surprise in a factor. CFA: Level II, Portfolio
    Management."""
    return expected + float(np.dot(sensitivities, surprises)) + specific
