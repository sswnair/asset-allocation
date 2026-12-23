"""Every performance measure for one approach, in one place."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import luck, ratios, returns, risk
from .theory import systematic_share

# key: (name, how to print it, whether more is better)
MEASURES = {
    "annual_return": ("Return a year", "pct", True),
    "average_return": ("Average return, simple", "pct", True),
    "real_return": ("Return a year after inflation", "pct", True),
    "growth": ("Growth of $1", "money", True),
    "volatility": ("Volatility", "pct", False),
    "downside_deviation": ("Downside deviation", "pct", False),
    "mean_absolute_deviation": ("Mean absolute deviation, monthly", "pct", False),
    "max_drawdown": ("Largest fall", "pct", False),
    "longest_drawdown": ("Longest time below a peak, months", "int", False),
    "worst_month": ("Worst month", "pct", True),
    "var_95": ("Value at risk, one month, 95%", "pct", False),
    "cvar_95": ("Expected shortfall, one month, 95%", "pct", False),
    "skewness": ("Skewness", "num", True),
    "excess_kurtosis": ("Excess kurtosis", "num", False),
    "coefficient_of_variation": ("Coefficient of variation", "num", False),
    "sharpe": ("Sharpe ratio", "num", True),
    "sortino": ("Sortino ratio", "num", True),
    "treynor": ("Treynor ratio", "pct", True),
    "m2": ("M-squared", "pct", True),
    "m2_alpha": ("M-squared alpha", "spct", True),
    "jensen_alpha": ("Jensen's alpha", "spct", True),
    "alpha_t": ("t-statistic of alpha", "snum", True),
    "appraisal": ("Appraisal ratio", "snum", True),
    "safety_first": ("Roy's safety-first ratio", "num", True),
    "mar": ("MAR ratio", "num", True),
    "calmar": ("Calmar ratio, last 3 years", "num", True),
    "gain_to_loss": ("Average gain to average loss", "num", True),
    "beta": ("Beta to the benchmark", "num", False),
    "systematic_share": ("Share of risk from the benchmark", "pct0", False),
    "active_return": ("Active return a year", "spct", True),
    "tracking_error": ("Tracking error", "pct", False),
    "information_ratio": ("Information ratio", "snum", True),
    "batting_average": ("Months ahead of the benchmark", "pct0", True),
    "upside_capture": ("Upside capture", "pct0", True),
    "downside_capture": ("Downside capture", "pct0", False),
    "capture_ratio": ("Capture ratio", "num", True),
    "turnover": ("Turnover a year", "pct0", False),
    "cost": ("Trading cost a year", "pct", False),
}


def measure(
    monthly, benchmark, cash, inflation: float, required: float, turnover: float, cost: float
) -> dict[str, float]:
    """All of MEASURES from monthly returns. inflation and required are annual
    rates: the change in consumer prices over the record, and the return the
    board expects, used as the threshold of the safety-first ratio. turnover
    and cost are yearly averages."""
    r, b, f = (np.asarray(x, dtype=float) for x in (monthly, benchmark, cash))
    years = r.size / 12
    growth = returns.annualize(returns.total_return(r), years)
    values = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    same = np.allclose(r, b, atol=1e-12)
    te = 0.0 if same else ratios.tracking_error(r, b)
    fit = luck.regress(r - f, b - f)
    sigma = risk.volatility(r, 12)
    return {
        "annual_return": growth,
        "average_return": returns.arithmetic_mean(r) * 12,
        "real_return": returns.real_return(growth, inflation),
        "growth": float(values[-1]),
        "volatility": sigma,
        "downside_deviation": risk.downside_deviation(r, f, 12),
        "mean_absolute_deviation": risk.mean_absolute_deviation(r),
        "max_drawdown": risk.max_drawdown(values),
        "longest_drawdown": risk.longest_drawdown(values),
        "worst_month": float(r.min()),
        "var_95": risk.historical_var(r),
        "cvar_95": risk.historical_cvar(r),
        "skewness": risk.skewness(r),
        "excess_kurtosis": risk.excess_kurtosis(r),
        "coefficient_of_variation": risk.coefficient_of_variation(r),
        "sharpe": ratios.sharpe_ratio(r, f),
        "sortino": ratios.sortino_ratio(r, f),
        "treynor": ratios.treynor_ratio(r, b, f),
        "m2": ratios.m_squared(r, b, f),
        "m2_alpha": ratios.m_squared_alpha(r, b, f),
        "jensen_alpha": 0.0 if same else ratios.jensen_alpha(r, b, f),
        "alpha_t": np.nan if same else float(fit["t"][0]),
        "appraisal": np.nan if same else ratios.appraisal_ratio(r, b, f),
        "safety_first": ratios.roy_safety_first(returns.arithmetic_mean(r) * 12, required, sigma),
        "mar": ratios.mar_ratio(r),
        "calmar": ratios.calmar_ratio(r),
        "gain_to_loss": ratios.gain_to_loss(r),
        "beta": risk.beta(r - f, b - f),
        "systematic_share": systematic_share(r - f, b - f),
        "active_return": ratios.active_return(r, b),
        "tracking_error": te,
        "information_ratio": np.nan if same else ratios.information_ratio(r, b),
        "batting_average": np.nan if same else ratios.batting_average(r, b),
        "upside_capture": ratios.upside_capture(r, b),
        "downside_capture": ratios.downside_capture(r, b),
        "capture_ratio": ratios.capture_ratio(r, b),
        "turnover": turnover,
        "cost": cost,
    }


def monthly_returns(value: pd.Series) -> pd.Series:
    """Returns of each finished calendar month from a daily value series that
    starts at a month end."""
    ends = value.groupby(value.index.to_period("M")).last()
    out = ends.pct_change().dropna()
    last = value.index[-1]
    if (last + pd.offsets.BDay(1)).to_period("M") == out.index[-1]:
        out = out.iloc[:-1]
    return out


def yearly_trading(trades: pd.DataFrame, years: float) -> tuple[float, float]:
    """Turnover and cost a year. Turnover counts purchases only, half of the
    value bought plus sold, which is how funds report it."""
    return float(trades["turnover"].sum() / 2.0 / years), float(trades["cost"].sum() / years)
