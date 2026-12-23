"""Where an active return came from."""

from __future__ import annotations

import numpy as np


def brinson_hood_beebower(weights, benchmark_weights, returns, benchmark_returns) -> dict[str, np.ndarray]:
    """The original model (Brinson, Hood and Beebower, 1986), by asset class:

        allocation  = (w - W) x B
        selection   = W x (R - B)
        interaction = (w - W) x (R - B)

    for portfolio weights w and returns R and benchmark weights W and
    returns B. The effects add up to the active return. CFA: Level III,
    Performance Measurement."""
    w, wb, r, b = (np.asarray(v, dtype=float) for v in (weights, benchmark_weights, returns, benchmark_returns))
    return {"allocation": (w - wb) * b, "selection": wb * (r - b), "interaction": (w - wb) * (r - b)}


def brinson_fachler(weights, benchmark_weights, returns, benchmark_returns) -> dict[str, np.ndarray]:
    """The same with allocation = (w - W) x (B - total benchmark return), so
    overweighting an asset class only earns credit if the class beat the
    benchmark (Brinson and Fachler, 1985). The totals match the original
    model's. CFA: Level III, Performance Measurement."""
    out = brinson_hood_beebower(weights, benchmark_weights, returns, benchmark_returns)
    w, wb, b = (np.asarray(v, dtype=float) for v in (weights, benchmark_weights, benchmark_returns))
    out["allocation"] = (w - wb) * (b - float(wb @ b))
    return out


def carino_factors(portfolio, benchmark) -> np.ndarray:
    """Factors that make each period's effects add up to the active return over
    the whole span (Carino, 1999). With period returns R and B and linked
    returns Rt and Bt:

        k(t) = [ln(1 + R) - ln(1 + B)] / (R - B)
        K    = [ln(1 + Rt) - ln(1 + Bt)] / (Rt - Bt)

    and the factor is k(t) / K. When the two returns are equal the ratio is
    1 / (1 + R). CFA: Level III, Performance Measurement."""
    r, b = np.asarray(portfolio, dtype=float), np.asarray(benchmark, dtype=float)

    def smooth(x: float, y: float) -> float:
        return 1.0 / (1.0 + x) if abs(x - y) < 1e-12 else (np.log1p(x) - np.log1p(y)) / (x - y)

    whole = smooth(float(np.prod(1 + r) - 1), float(np.prod(1 + b) - 1))
    return np.array([smooth(x, y) for x, y in zip(r, b)]) / whole


def link(effects, portfolio, benchmark) -> np.ndarray:
    """Effects per period (rows) and source (columns), linked with Carino's
    factors: one figure per source, adding up to the total active return."""
    return carino_factors(portfolio, benchmark) @ np.asarray(effects, dtype=float)
