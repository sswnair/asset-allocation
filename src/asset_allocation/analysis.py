"""The questions the report answers, worked out from one run."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import active, attribution, factors, goals, luck, measures, ratios, rebalance, risk, theory
from .estimates import grinold_kroner, implied_returns, implied_risk_aversion, singer_terhaar
from .engine import on_schedule, simulate
from .frontier import Frontier, resampled
from .inputs import MONTH, N
from .market import BOND_FUNDS, CORE, EQUITY_FUND, OTHER_FUNDS, TRADING_DAYS, Market, expand, mix_returns
from .pipeline import COST, LAUNCH, Dataset, Results, explain, run
from .policy import (
    CLASSES,
    RISKY,
    assumptions,
    bond_mix,
    changes,
    holdings,
    policies,
    published_returns,
    size,
    study_mixes,
)
from .returns import (
    annualize,
    bond_equivalent_yield,
    continuously_compounded,
    geometric_mean,
    harmonic_mean,
    holding_period_return,
    holding_period_yield,
    money_market_yield,
    money_weighted_return,
    price_and_income_return,
    real_return,
    tbill_price,
    time_weighted_return,
    total_return,
)
from .sectors import SECTORS, sector_split
from .strategic import reshape

LONG = 20
INTEGRATION = 0.8  # Singer and Terhaar's estimate for developed markets


# ---------------------------------------------------------------------------
# Are the stand-ins good enough?
# ---------------------------------------------------------------------------


def fund_check(data_folder, data: Dataset) -> pd.DataFrame:
    """The index funds against CalPERS' published figures, over the same
    periods: each strategy's benchmark, with the targets and the bond
    benchmark in force at each date, and each asset class's."""
    market = data.market
    core = market.funds[list(CORE)]
    edges = [*changes(data_folder), pd.Timestamp.max]

    def through_time(weights) -> pd.Series:
        parts = []
        for start, end in zip(edges[:-1], edges[1:]):
            piece = core[(core.index >= start) & (core.index < end)]
            if len(piece):
                parts.append(mix_returns(piece, weights(start)))
        return pd.concat(parts)

    series = {
        f"Strategy {s}": through_time(
            lambda d, s=s: expand(policies(data_folder, d)[s].target, bond_mix(data_folder, d))[: len(CORE)]
        )
        for s in (1, 2, 3)
    }
    series["Equities"] = market.funds[EQUITY_FUND]
    series["Bonds"] = through_time(lambda d: expand([0, 1, 0, 0, 0, 0], bond_mix(data_folder, d))[: len(CORE)])
    series.update({name: market.funds[fund] for name, fund in OTHER_FUNDS.items() if name != "Cash"})
    rows = []
    for _, r in published_returns(data_folder).iterrows():
        if not str(r["years"]).isdigit():
            continue
        years, end = int(r["years"]), r["as_of"]
        s = series[r["what"]]
        start = end - pd.DateOffset(years=years) + pd.offsets.MonthEnd(0)
        if s.index[0] > start + pd.offsets.BDay(3) or s.index[-1] < end - pd.offsets.BDay(3):
            continue  # the funds do not cover the period
        span = s[(s.index > start) & (s.index <= end)]
        rows.append({
            "what": r["what"],
            "as_of": end,
            "years": years,
            "funds": annualize(total_return(span), years),
            "published": r["benchmark"],
            "net": r["net"],
        })
    out = pd.DataFrame(rows)
    out["gap"] = out["funds"] - out["published"]
    return out


def study_check(data_folder) -> pd.DataFrame:
    """The board's 2026 study rebuilt: the volatility and net return of every
    candidate mix from the published assumptions, against CalPERS' own
    figures. The study used the assumptions of the second quarter of 2025."""
    a = assumptions(data_folder, "2025-06-30")
    average = a.average(a.compound[LONG])
    out = study_mixes(data_folder)
    rows = []
    for name, r in out.iterrows():
        w = np.append(r[list(RISKY)].to_numpy(dtype=float), 0.0)
        sigma = risk.portfolio_volatility(w, a.cov)
        rows.append({
            "mix": name,
            "volatility": sigma,
            "published_volatility": r["volatility"],
            "return": theory.geometric_from_arithmetic(risk.portfolio_return(w, average), sigma) - 0.00085,
            "published_return": r["net_return"],
        })
    return pd.DataFrame(rows).set_index("mix")


# ---------------------------------------------------------------------------
# What to expect from here
# ---------------------------------------------------------------------------


def expected(results: Results, side: dict) -> pd.DataFrame:
    """Expected compound returns a year for each asset class, four ways:

    - the board's 20-year assumptions, and the same brought up to today;
    - the returns that would make the trust's own targets the best mix
      (reverse optimization), with the board's risk and its expected premium;
    - Singer and Terhaar's equilibrium, with the trust's mix as the world
      portfolio and 80% integration;
    - what each class has earned since the funds began."""
    data, board = results.data, results.data.board
    w = data.policies[1].target
    now = results.outlook[LONG]
    average, cash = board.average(now), now[N]
    sigma = board.volatility
    mix_sigma = risk.portfolio_volatility(w, board.cov)
    premium = risk.portfolio_return(w, average) - cash
    implied = implied_returns(w, board.cov, implied_risk_aversion(premium, mix_sigma), cash)
    rho = board.cov @ w / (sigma * mix_sigma)
    equilibrium = np.array([cash + singer_terhaar(s, c, premium / mix_sigma, INTEGRATION) for s, c in zip(sigma, rho)])
    equilibrium[N] = implied[N] = cash
    classes = data.market.classes
    years = (classes.index[-1] - classes.index[0]).days / 365.25
    past = np.array([annualize(total_return(classes[c]), years) for c in CLASSES])
    table = pd.DataFrame(
        {
            "board_5": board.compound[5],
            "today_5": results.outlook[5],
            "board_20": board.compound[LONG],
            "today_20": now,
            "implied": implied - sigma**2 / 2,
            "equilibrium": equilibrium - sigma**2 / 2,
            "past": past,
            "volatility": sigma,
        },
        index=list(CLASSES),
    )
    table.attrs["blocks"] = grinold_kroner(side["dividend_yield"], side["breakeven"], side["real_growth"])
    table.attrs["since"] = (1.0 + classes[classes.index > board.as_of]).prod() - 1.0
    table.attrs["risk_aversion"] = implied_risk_aversion(premium, mix_sigma)
    return table


@dataclass
class Prospect:
    """What a set of class weights offers, on the board's assumptions."""

    compound: float
    average: float
    sigma: float
    var: float  # the loss in a bad year, one in twenty
    cvar: float
    loss_chance: float  # of losing money over one year
    goal_chance: float  # of earning the board's expected return over the horizon
    sharpe: float
    diversification: float  # volatility over the average of the classes' own
    effective: float  # how many equal positions it is as spread out as


def prospect(results: Results, weights, horizon: int = LONG) -> Prospect:
    """The outlook for class weights held at those weights."""
    board, now = results.data.board, results.outlook[horizon]
    average = board.average(now)
    mean, sigma = risk.portfolio_return(weights, average), risk.portfolio_volatility(weights, board.cov)
    return Prospect(
        compound=theory.geometric_from_arithmetic(mean, sigma),
        average=mean,
        sigma=sigma,
        var=risk.parametric_var(mean, sigma),
        cvar=risk.parametric_cvar(mean, sigma),
        loss_chance=ratios.shortfall_probability(mean, 0.0, sigma),
        goal_chance=goals.chance_of_return(mean, sigma, horizon, results.data.required),
        sharpe=(mean - now[N]) / sigma,
        diversification=risk.diversification_ratio(weights, board.cov),
        effective=theory.effective_assets(weights),
    )


def limit_sets(results: Results) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    p = results.data.policies[1]
    return {"trust": (p.low[:N], p.high[:N]), "study": results.data.limits, "none": (np.zeros(N), np.ones(N))}


def frontier(results: Results, horizon: int = LONG, limits: str = "study", points: int = 60) -> pd.DataFrame:
    """The efficient frontier on the board's assumptions: weights, compound
    return and volatility."""
    board = results.data.board
    average = board.average(results.outlook[horizon])[:N]
    f = Frontier(average, board.cov[:N, :N], *limit_sets(results)[limits])
    mixes = f.curve(points)
    out = pd.DataFrame(mixes, columns=list(RISKY))
    out["sigma"] = [f.sigma(w) for w in mixes]
    out["average"] = mixes @ average
    out["compound"] = out["average"] - out["sigma"] ** 2 / 2
    return out


def by_risk_aversion(results: Results, levels=(1, 2, 3, 4, 6, 8, 10)) -> pd.DataFrame:
    """For each risk aversion: the frontier mix with the highest utility, and
    the split between Treasury bills and the best Sharpe mix (the capital
    allocation line), which goes above 100% where the investor would borrow
    if it cost nothing extra."""
    board, now = results.data.board, results.outlook[LONG]
    average, cash = board.average(now)[:N], now[N]
    f = Frontier(average, board.cov[:N, :N], *results.data.limits)
    tangent = f.best_sharpe(cash)
    rows = []
    for a in levels:
        w = f.best_utility(a)
        sigma = f.sigma(w)
        rows.append({
            "aversion": a,
            **dict(zip(RISKY, w)),
            "compound": f.expected(w) - sigma**2 / 2,
            "sigma": sigma,
            "utility": theory.utility(f.expected(w), sigma, a),
            "risky_share": theory.risky_share(f.expected(tangent), cash, f.sigma(tangent), a),
        })
    return pd.DataFrame(rows).set_index("aversion")


def bill_yields(results: Results) -> dict[str, float]:
    """The latest 3-month Treasury bill rate under each quoting convention."""
    market = results.data.market
    rate, days = float(market.bills.iloc[-1]), 91
    price = tbill_price(rate, days)
    return {
        "discount": rate,
        "holding_period": holding_period_yield(price),
        "money_market": money_market_yield(price, days),
        "bond_equivalent": bond_equivalent_yield(price, days),
        "effective": results.known[results.last].cash,
    }


def same_risk(results: Results) -> dict:
    """Two ways to take Strategy 1's volatility with more expected return: the
    frontier mix with the same volatility, inside the study's limits, and
    the maximum Sharpe mix with borrowing at the bill rate (the capital
    allocation line)."""
    board, now = results.data.board, results.outlook[LONG]
    average, cash = board.average(now)[:N], now[N]
    f = Frontier(average, board.cov[:N, :N], *results.data.limits)
    own = results.data.policies[1].target[:N]
    sigma, best, tangent = f.sigma(own), f.for_risk(f.sigma(own)), f.best_sharpe(cash)
    return {
        "sigma": sigma,
        "own": theory.geometric_from_arithmetic(f.expected(own), sigma),
        "weights": best,
        "frontier": theory.geometric_from_arithmetic(f.expected(best), f.sigma(best)),
        "line": theory.geometric_from_arithmetic(
            theory.capital_allocation_line(cash, f.expected(tangent), f.sigma(tangent), sigma), sigma
        ),
        "share": sigma / f.sigma(tangent),
    }


def by_age(results: Results, ages=(30, 40, 50, 60, 70)) -> pd.DataFrame:
    """The 120-minus-age rule of thumb, and the risk aversion at which the
    frontier holds the same share in equities."""
    board, now = results.data.board, results.outlook[LONG]
    f = Frontier(board.average(now)[:N], board.cov[:N, :N], *results.data.limits)
    levels = np.linspace(0.2, 10, 491)
    shares = np.array([f.best_utility(a)[0] for a in levels])
    rows = {}
    for age in ages:
        share = goals.age_rule(age)
        within = np.flatnonzero(shares >= share)
        rows[age] = {"equities": share, "aversion": float(levels[within[-1]]) if within.size else np.nan}
    return pd.DataFrame(rows).T


def steadier(results: Results, draws: int = 500) -> pd.DataFrame:
    """The best Sharpe mix from one optimization and from many resampled ones,
    each simulating twenty years."""
    board, now = results.data.board, results.outlook[LONG]
    average, cov = board.average(now)[:N], board.cov[:N, :N]
    once = Frontier(average, cov, *results.data.limits).best_sharpe(now[N])
    many = resampled(average, cov, *results.data.limits, now[N], years=LONG, draws=draws)
    return pd.DataFrame({"once": once, "resampled": many}, index=list(RISKY))


GOAL_YEARS = (1, 3, 5, 10, 20)
GOAL_ODDS = (0.75, 0.85, 0.90, 0.95, 0.99)


def goal_table(results: Results) -> dict[str, pd.DataFrame]:
    """For each horizon and required probability, the strategic mix, or
    Treasury bills, whose lowest likely return is highest, and that return.
    Rules that change their weights are left out, since today's weights say
    little about what they will hold. Compound returns are used, because
    over several years they are what an investor ends up with."""
    names, values = pd.DataFrame(index=GOAL_ODDS, columns=GOAL_YEARS, dtype=object), pd.DataFrame(
        index=GOAL_ODDS, columns=GOAL_YEARS, dtype=float
    )
    offers = {k: prospect(results, a.today) for k, a in results.approaches.items() if a.kind in ("Policy", "Long-term")}
    offers["bills"] = prospect(results, np.eye(N + 1)[N])
    for p in GOAL_ODDS:
        for y in GOAL_YEARS:
            scores = {k: goals.lowest_likely_return(o.compound, o.sigma, y, p) for k, o in offers.items()}
            best = max(scores, key=scores.get)
            names.loc[p, y], values.loc[p, y] = best, scores[best]
    return {"best": names, "return": values}


def doubling(results: Results, keys: list[str], years=(10, 15, 20, 30)) -> pd.DataFrame:
    """The return a year that doubles money over each horizon, and each
    mix's chance of getting there on the board's assumptions."""
    rows = {}
    for y in years:
        need = goals.required_return(1.0, 2.0, y)
        rows[y] = {
            "needed": need,
            **{
                k: goals.chance_of_return(o.average, o.sigma, y, need)
                for k in keys
                for o in [prospect(results, results.approaches[k].today)]
            },
        }
    return pd.DataFrame(rows).T


def wealth(results: Results, keys: list[str], years: int = LONG, paths: int = 5000) -> dict[str, pd.DataFrame]:
    """Percentiles of the growth of $1 for a few approaches' weights today, by
    simulation on the board's assumptions with history's shape."""
    data, board = results.data, results.data.board
    now = results.outlook[LONG]
    average = board.average(now)
    by_month = (1.0 + data.market.classes).groupby(data.market.dates.to_period("M")).prod() - 1.0
    history = by_month.iloc[1:-1].to_numpy()
    months = reshape(history[:, :N], average[:N] / 12, board.volatility[:N] / np.sqrt(12))
    months = np.column_stack([months, np.full(len(months), (1 + now[N]) ** (1 / 12) - 1)])
    out = {}
    for k in keys:
        paths_ = goals.simulate_wealth(months, results.approaches[k].today, years, paths)
        out[k] = pd.DataFrame(
            np.quantile(paths_, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0).T, columns=["p5", "p25", "p50", "p75", "p95"]
        )
    return out


# ---------------------------------------------------------------------------
# The trust's own portfolio
# ---------------------------------------------------------------------------


def drift(results: Results, data_folder) -> pd.DataFrame:
    """Where the trust's last published holdings would be today if nobody had
    traded: the actual weights on that date moved by each class's return."""
    when, dollars = holdings(data_folder)
    market = results.data.market
    since = market.classes[market.dates > when]
    p = results.data.policies[1]
    then = dollars / dollars.sum()
    grown = then * (1.0 + since).prod().to_numpy()
    now = grown / grown.sum()
    out = pd.DataFrame(
        {
            "published": then,
            "today": now,
            "target": p.target,
            "low": p.low,
            "high": p.high,
            "return": (1.0 + since).prod().to_numpy() - 1.0,
        },
        index=list(CLASSES),
    )
    out["breach"] = p.breaches(now)
    out.attrs["as_of"], out.attrs["dollars"] = when, dollars
    return out


def risk_budget(results: Results) -> pd.DataFrame:
    """Who carries the risk in Strategy 1: marginal and absolute contributions
    to volatility on the last three years of prices, the share of the
    total, the ratio of expected excess return to marginal risk, component
    value at risk, and the return the CAPM asks for each class's beta when
    Strategy 1 stands in for the market."""
    known, data = results.known[results.last], results.data
    w = data.policies[1].target[:N]
    average, cash = data.board.average(results.outlook[LONG])[:N], results.outlook[LONG][N]
    sigma = risk.portfolio_volatility(w, known.cov)
    required = theory.capm(cash, known.beta, risk.portfolio_return(w, average))
    return pd.DataFrame(
        {
            "expected": average,
            "capm": required,
            "weight": w,
            "mctr": risk.marginal_contribution(w, known.cov),
            "actr": risk.risk_contribution(w, known.cov),
            "share": risk.risk_contribution(w, known.cov) / sigma,
            "reward": risk.excess_return_to_mctr(w, known.cov, average, cash),
            "component_var": risk.component_var(w, known.cov),
            "beta": known.beta,
        },
        index=list(RISKY),
    )


def volatility_now(results: Results) -> dict[str, float]:
    """Strategy 1's volatility by several clocks, all annual."""
    market = results.data.market
    w = results.data.policies[1].target
    daily = market.classes.to_numpy() @ w
    omega, alpha, beta_ = risk.garch_fit(daily)
    ahead = risk.garch_filter(daily - daily.mean(), omega, alpha, beta_)[-1]
    year = np.sqrt(252)
    return {
        "ewma": float(np.sqrt(risk.ewma_variance(daily, 0.94)[-1]) * year),
        "ladder": results.ladder.volatility(w, results.last),
        "garch": float(np.sqrt(risk.garch_forecast(ahead, omega, alpha, beta_, MONTH)) * year),
        "garch_long_run": float(np.sqrt(omega / (1 - alpha - beta_)) * year),
        "alpha": alpha,
        "beta": beta_,
        "three_years": risk.volatility(daily[-756:]) * year,
        "all": risk.volatility(daily) * year,
        "board": results.data.board_risk,
    }


def correlations(results: Results) -> pd.DataFrame:
    """Correlations between the five risky classes: the last three years of
    daily returns above the diagonal, the board's assumptions below it."""
    x = results.data.market.classes.iloc[-results.history.window :]
    board = results.data.board
    given = board.cov / np.outer(board.volatility, board.volatility)
    table = np.eye(N)
    for i in range(N):
        for j in range(N):
            if i != j:
                table[i, j] = risk.correlation(x[RISKY[i]], x[RISKY[j]]) if j > i else given[i, j]
    return pd.DataFrame(table, index=list(RISKY), columns=list(RISKY))


def volatility_path(results: Results) -> pd.DataFrame:
    """Strategy 1's expected volatility at each month end, and the step the
    risk ladder asks for: from 0, Strategy 1, to 3, Treasury bills."""
    w = results.data.policies[1].target
    days = [int(t) for t in results.ends if t >= results.first - 1]
    if days[-1] != results.last:
        days.append(results.last)
    return pd.DataFrame(
        {
            "volatility": [results.ladder.volatility(w, t) for t in days],
            "step": [results.ladder.position(t) for t in days],
        },
        index=results.dates[days],
    )


def value_at_risk(results: Results, levels=(0.95, 0.99)) -> pd.DataFrame:
    """Strategy 1's one-day value at risk by the curriculum's three methods,
    and the average loss beyond it, on the last three years of prices."""
    known, w = results.known[results.last], results.data.policies[1].target
    daily = results.data.market.classes.to_numpy()[-results.history.window :] @ w
    mean, sigma = float(w[:N] @ known.raw_mean) / TRADING_DAYS, risk.portfolio_volatility(w[:N], known.cov) / np.sqrt(
        TRADING_DAYS
    )
    return pd.DataFrame({
        c: {
            "parametric": risk.parametric_var(mean, sigma, c),
            "historical": risk.historical_var(daily, c),
            "monte_carlo": risk.monte_carlo_var(mean, sigma, c),
            "parametric_cvar": risk.parametric_cvar(mean, sigma, c),
            "historical_cvar": risk.historical_cvar(daily, c),
        }
        for c in levels
    }).T


def var_of_the_tilts(results: Results, confidence: float = 0.95) -> dict[str, float]:
    """What today's tactical tilts do to Strategy 1's value at risk over a
    month: the change in the total (incremental), and how far the tilts
    could fall behind the policy (relative)."""
    known, own, new = results.known[results.last], results.data.policies[1].target[:N], results.tilt.weights[:N]
    month = known.cov / 12
    return {
        "before": risk.parametric_var(0.0, risk.portfolio_volatility(own, month), confidence),
        "incremental": risk.incremental_var(own, new, month, confidence),
        "relative": risk.relative_var(new, own, month, confidence),
    }


def var_check(results: Results, confidence: float = 0.95) -> dict[str, float]:
    """How often Strategy 1 really lost more in a day than its value at risk.
    Each month uses the figure known at the month end before it."""
    w = results.data.policies[1].target
    daily = results.data.market.classes.to_numpy() @ w
    days = [int(t) for t in results.ends if t >= results.first]
    over = count = 0
    for a, b in zip(days, [*days[1:], results.last]):
        known = results.known[a]
        limit = risk.parametric_var(
            float(w[:N] @ known.raw_mean) / TRADING_DAYS,
            risk.portfolio_volatility(w[:N], known.cov) / np.sqrt(TRADING_DAYS),
            confidence,
        )
        over += int((daily[a + 1 : b + 1] < -limit).sum())
        count += b - a
    return {"over": over, "days": count, "share": over / count, "expected": 1.0 - confidence}


def falls(returns: pd.Series, count: int = 6) -> pd.DataFrame:
    """The deepest falls in a daily return series, from a high to the lowest
    point before the next high, deepest first."""
    value = (1.0 + returns).cumprod()
    spells = (value >= value.cummax()).cumsum()
    rows = [
        {"start": part.index[0], "end": part.idxmin(), "loss": float(part.min() / part.iloc[0] - 1.0)}
        for _, part in value.groupby(spells)
    ]
    return pd.DataFrame(rows).sort_values("loss").head(count).reset_index(drop=True)


def stress(results: Results, keys: list[str], count: int = 6) -> pd.DataFrame:
    """What today's weights would have lost in the worst falls of world
    equities since the funds began, bought at each high and left alone."""
    classes = results.data.market.classes
    worst = falls(classes["Equities"], count).sort_values("start").reset_index(drop=True)
    for k in keys:
        w = results.approaches[k].today
        worst[k] = [
            float(w @ (1.0 + classes[(classes.index > a) & (classes.index <= b)]).prod().to_numpy() - 1.0)
            for a, b in zip(worst["start"], worst["end"])
        ]
    return worst


# ---------------------------------------------------------------------------
# Rebalancing
# ---------------------------------------------------------------------------


def rebalancing(results: Results, cost: float = COST) -> pd.DataFrame:
    """Strategy 1's targets held under different trading rules."""
    data, market, first = results.data, results.data.market, results.first
    p, mix = data.policies[1], market.mix
    goal, ends = expand(p.target, mix), results.ends
    every_day = set(range(first, len(market.dates)))
    rules = {
        "Never": rebalance.never(),
        "Every day": rebalance.calendar(goal, every_day),
        "Every month": rebalance.calendar(goal, rebalance.spacing(ends, first, 1)),
        "Every quarter": rebalance.calendar(goal, rebalance.spacing(ends, first, 3)),
        "Every year": rebalance.calendar(goal, rebalance.spacing(ends, first, 12)),
        "At the trust's limits": rebalance.by_range(p, mix),
        "At the trust's limits, halfway back": rebalance.by_range(p, mix, halfway=True),
        "At half the trust's limits": rebalance.by_range(p, mix, share=0.5),
        "Norway's rule: 2 points at month end": rebalance.norway(p, mix, rebalance.spacing(ends, first, 1)),
    }
    bench, cash = results.monthly["benchmark"], results.cash
    years = len(bench) / 12
    rows, equities = {}, {}
    for name, plan in rules.items():
        r = simulate(market.funds.to_numpy(), market.dates, first, goal, plan, cost)
        equities[name] = pd.Series(r.class_weights()[:, 0], index=r.value.index)
        m = measures.monthly_returns(r.value)
        off = np.abs(r.class_weights()[:, 0] - p.target[0])
        turnover, paid = measures.yearly_trading(r.trades, years)
        rows[name] = {
            "annual_return": annualize(total_return(m), years),
            "volatility": risk.volatility(m, 12),
            "sharpe": ratios.sharpe_ratio(m, cash),
            "tracking_error": ratios.tracking_error(m, bench),
            "trades": len(r.trades) / years,
            "turnover": turnover,
            "cost": paid,
            "farthest": float(off.max()),
            "equities_now": float(r.class_weights()[-1, 0]),
            "max_drawdown": risk.max_drawdown(np.concatenate([[1.0], np.cumprod(1.0 + m)])),
        }
    table, shares = pd.DataFrame(rows).T, pd.DataFrame(equities)
    table.attrs["equities"] = shares.groupby(shares.index.to_period("M")).last()
    return table


def corridors(results: Results, risk_aversion: float = 4.0) -> pd.DataFrame:
    """How wide each class's range should be, from its volatility and its
    correlation with the rest of the trust's portfolio."""
    p, known = results.data.policies[1], results.known[results.last]
    w = p.target[:N]
    rows = {}
    for i, name in enumerate(RISKY):
        rest = w.copy()
        rest[i] = 0.0
        rest /= rest.sum()
        sigma, other = float(np.sqrt(known.cov[i, i])), risk.portfolio_volatility(rest, known.cov)
        rho = float(known.cov[i] @ rest / (sigma * other))
        rows[name] = {
            "volatility": sigma,
            "correlation": rho,
            "corridor": rebalance.corridor(p.target[i], sigma, other, rho, COST, risk_aversion),
            "limit": p.high[i] - p.target[i],
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Skill, luck and where the return came from
# ---------------------------------------------------------------------------


def sources_of_return(results: Results) -> pd.DataFrame:
    """Each approach's total active return over the record split into asset
    allocation, what was held inside the classes, and costs."""
    rows = {}
    for k in results.approaches:
        e = explain(results, k)
        rows[k] = {
            **{c: e["allocation"][i] for i, c in enumerate(CLASSES)},
            "allocation": float(e["allocation"].sum()),
            "selection": float(e["selection"].sum()),
            "cost": e["cost"],
            "active": e["active"],
        }
    return pd.DataFrame(rows).T


def neutral_sectors(results: Results, cost: float = COST) -> pd.Series:
    """Monthly returns of the sector funds held at market weights, with no
    tilt: what the sector approach earned just from the funds it uses."""
    data, market = results.data, results.data.market
    target = data.policies[1].target

    def weights(t: int) -> np.ndarray:
        split = sector_split(market, data.sectors, t, 0.0)
        return expand(target, market.mix, None if split is None else split[0])

    days = [int(t) for t in results.ends if t >= results.first]
    r = simulate(
        market.funds.to_numpy(),
        market.dates,
        results.first,
        weights(results.first - 1),
        on_schedule({t: weights(t) for t in days}),
        cost,
    )
    return measures.monthly_returns(r.value)


def last_month(results: Results) -> dict:
    """The tilts' value added in the last finished month: the active weights
    decided at the month end before, times each class's return."""
    days = [int(t) for t in results.ends if t >= results.first]
    a, b = days[-2], days[-1]
    logs = results.history.logs
    earned = np.expm1(logs[b + 1] - logs[a + 2])  # from the close after the decision
    then, policy = results.tilt_log[a].weights, results.data.policies[1].target
    return {
        "month": pd.Period(results.dates[b], freq="M"),
        "value": active.value_added(then, policy, earned),
        "active": then - policy,
        "returns": earned,
    }


def with_active(results: Results, key: str) -> dict:
    """The best Sharpe ratio from adding an approach's active bets to the
    benchmark in the right amount, and that amount as a tracking error, if
    its information ratio lasted."""
    m, cash = results.monthly, results.cash
    base, ir = ratios.sharpe_ratio(m["benchmark"], cash), ratios.information_ratio(m[key], m["benchmark"])
    return {
        "key": key,
        "information_ratio": ir,
        "benchmark": base,
        "combined": active.combined_sharpe(base, ir),
        "active_risk": active.optimal_active_risk(ir, base, risk.volatility(m["benchmark"] - cash, 12)),
        "tracking_error": ratios.tracking_error(m[key], m["benchmark"]),
    }


def sector_test(results: Results, neutral: pd.Series) -> dict[str, float]:
    """The sector tilts against the same funds with no tilt: the gap in
    annual return, its t-statistic, and the bootstrap p-value of the gap in
    Sharpe ratios."""
    tilted, cash, years = results.monthly["sectors"], results.cash, len(neutral) / 12
    funds = annualize(total_return(neutral), years)
    return {
        "funds": funds,
        "tilt": annualize(total_return(tilted), years) - funds,
        "t": luck.mean_t_stat(tilted - neutral),
        "p": luck.sharpe_difference(tilted - cash, neutral - cash, draws=2000)["p"],
    }


def skill(results: Results, keys: list[str]) -> pd.DataFrame:
    """Tests of each approach against the policy benchmark: the t-statistic of
    its active return, and a bootstrap of the gap in Sharpe ratios. The
    last column is the chance that its Sharpe ratio is real once the number
    of approaches tried is counted (the deflated Sharpe ratio)."""
    m, cash = results.monthly, results.cash
    excess = m.sub(cash, axis=0)
    per_month = {k: excess[k].mean() / excess[k].std() for k in keys}
    rows = {}
    for k in keys:
        gap = luck.sharpe_difference(excess[k], excess["benchmark"], draws=2000)
        rows[k] = {
            "active_t": luck.mean_t_stat(m[k] - m["benchmark"]),
            "sharpe_gap": gap["difference"] * np.sqrt(12),
            "p": gap["p"],
            "low": gap["low"] * np.sqrt(12),
            "high": gap["high"] * np.sqrt(12),
            "deflated": luck.deflated_sharpe(excess[k], list(per_month.values())),
        }
    return pd.DataFrame(rows).T


def law(results: Results) -> dict[str, float]:
    """The fundamental law applied to the tactical tilts: how good the signal
    was at ranking asset classes, how much of it the limits let through, and
    the information ratio that implies against the one realized."""
    p = results.data.policies[1]
    logs = results.history.logs
    days = [int(t) for t in results.ends if t >= results.first]
    skill_, transfer = [], []
    for a, b in zip(days[:-1], days[1:]):
        t = results.tilt_log[a]
        sigma = np.sqrt(np.diag(results.known[a].cov))
        realized = np.expm1(logs[b + 1] - logs[a + 1])[:N]
        view = t.view - t.implied
        skill_.append(active.information_coefficient(view / sigma, (realized - p.target[:N] @ realized) / sigma))
        change = t.weights[:N] - p.target[:N]
        if np.abs(change).sum() > 1e-9 and np.abs(view).sum() > 1e-9:
            transfer.append(active.transfer_coefficient(change, view, sigma))
    ic, tc, breadth = float(np.mean(skill_)), float(np.mean(transfer)), N * 12.0
    m = results.monthly
    bench = ratios.sharpe_ratio(m["benchmark"], results.cash)
    realized_ir = ratios.information_ratio(m["tilts"], m["benchmark"])
    return {
        "skill": ic,
        "skill_t": luck.mean_t_stat(np.array(skill_)),
        "transfer": tc,
        "breadth": breadth,
        "expected": active.fundamental_law(ic, breadth, tc),
        "realized": realized_ir,
        "active_share": active.active_share(results.tilt.weights, p.target),
        "benchmark_sharpe": bench,
    }


FACTOR_NAMES = ("Equities", "Interest rates", "Credit", "Inflation", "Commodities", "Real estate")


def factor_returns(results: Results) -> pd.DataFrame:
    """Six factors built from the funds, by month: world equities, long
    Treasuries and commodities less bills; high yield less mortgage bonds
    (credit); inflation-linked less long Treasuries; and real estate less
    equities."""
    f = results.data.market.funds.iloc[results.first :]
    month = f.index.to_period("M")
    m = ((1.0 + f).groupby(month).prod() - 1.0).loc[results.monthly.index]
    c = results.cash
    return pd.DataFrame({
        "Equities": m["VT"] - c,
        "Interest rates": m[BOND_FUNDS["Long Treasuries"]] - c,
        "Credit": m[BOND_FUNDS["High yield"]] - m[BOND_FUNDS["Mortgage bonds"]],
        "Inflation": m["TIP"] - m[BOND_FUNDS["Long Treasuries"]],
        "Commodities": m["GSG"] - c,
        "Real estate": m["RWO"] - m["VT"],
    })


def exposures(results: Results, keys: list[str]) -> pd.DataFrame:
    """Factor betas of each approach, the monthly alpha left over with its
    t-statistic, and how the active risk splits between factors and the
    rest."""
    x, m, c = factor_returns(results), results.monthly, results.cash
    rows = {}
    for k in keys:
        fit = factors.factor_risk(m[k] - c, x)
        against = factors.factor_risk(m[k] - m["benchmark"], x)
        total = against["factor_variance"] + against["specific_variance"]
        rows[k] = {
            **dict(zip(FACTOR_NAMES, fit["betas"])),
            "alpha": fit["alpha"] * 12,
            "alpha_t": fit["t"][0],
            "r2": fit["r2"],
            "active_factor_share": against["factor_variance"] / total,
        }
    return pd.DataFrame(rows).T


def month_by_factor(results: Results, keys: list[str]) -> pd.DataFrame:
    """The last finished month through a factor model: the return expected
    from the average month, each factor's surprise times the beta, and what
    is specific to the approach."""
    x, m, c = factor_returns(results), results.monthly, results.cash
    surprise = (x.iloc[-1] - x.mean()).to_numpy()
    rows = {}
    for k in keys:
        fit = factors.factor_risk(m[k] - c, x)
        usual = float((m[k] - c).mean() + c.iloc[-1])
        parts = fit["betas"] * surprise
        specific = float(fit["residuals"][-1])
        rows[k] = {
            "expected": usual,
            **dict(zip(FACTOR_NAMES, parts)),
            "specific": specific,
            "return": factors.macro_surprise_return(usual, fit["betas"], surprise, specific),
        }
    return pd.DataFrame(rows).T


def style(results: Results, key: str) -> pd.DataFrame:
    """Sharpe's style analysis of one approach's monthly returns against the
    six asset classes, next to the weights it really held on average."""
    m = ((1.0 + results.data.market.classes).groupby(results.dates.to_period("M")).prod() - 1.0).loc[
        results.monthly.index
    ]
    held = results.approaches[key].run.class_weights().mean(axis=0)
    return pd.DataFrame(
        {"style": factors.style_weights(results.monthly[key], m.to_numpy()), "held": held}, index=list(CLASSES)
    )


# ---------------------------------------------------------------------------
# Other questions an investor asks
# ---------------------------------------------------------------------------


def many_ways(results: Results, paid: pd.DataFrame) -> dict[str, float]:
    """Strategy 1's record measured in the ways the curriculum teaches, and
    the last twelve months of world equities split into price and income."""
    r = results.monthly["cerbt1"].to_numpy()
    years, value = len(r) / 12, float(np.prod(1.0 + r))
    growth = annualize(value - 1.0, years)
    world = results.data.market.funds[EQUITY_FUND]
    world = world[world.index > results.dates[-1] - pd.DateOffset(years=1)]
    income = paid[paid["fund"] == EQUITY_FUND].set_index("date")["income"].reindex(world.index).fillna(0.0)
    price = ((1.0 + world) / (1.0 + income)).cumprod()
    gain, received = price_and_income_return(1.0, float(price.iloc[-1]), float((income * price).sum()))
    return {
        "holding_period": holding_period_return(1.0, value),
        "annualized": growth,
        "geometric_month": geometric_mean(r),
        "arithmetic_month": float(np.mean(r)),
        "arithmetic_year": float(np.mean(r)) * 12,
        "continuous": continuously_compounded(growth),
        "real": real_return(growth, results.inflation),
        "world_price": gain,
        "world_income": received,
    }


def savers(results: Results, keys: list[str]) -> pd.DataFrame:
    """A lump sum against the same amount every month, over the record. The
    lump sum earns the time-weighted return, the saver the money-weighted
    one. The saver's average cost is the harmonic mean of the prices paid."""
    rows = {}
    for k in keys:
        path = np.concatenate([[1.0], np.cumprod(1.0 + results.monthly[k].to_numpy())])
        n = len(path) - 1
        units = np.sum(1.0 / path[:-1])
        flows = np.append(np.full(n, -1.0), units * path[-1])
        account = np.concatenate([[0.0], np.cumsum(1.0 / path[:-1]) * path[1:]])  # before each month's payment
        weighted = time_weighted_return(account, np.append(np.ones(n), 0.0))
        rows[k] = {
            "lump_sum": annualize(path[-1] - 1.0, n / 12),
            "time_weighted": annualize(weighted, n / 12),
            "monthly": money_weighted_return(flows, np.arange(n + 1) / 12),
            "average_cost": harmonic_mean(path[:-1]) / path[-1],
            "worth": units * path[-1] / n,
        }
    return pd.DataFrame(rows).T


def by_year(results: Results, keys: list[str]) -> pd.DataFrame:
    """Returns by calendar year. The first and last are part years."""
    m = results.monthly[["benchmark", *keys]]
    out = (1.0 + m).groupby(m.index.year).prod() - 1.0
    last = results.dates[-1]
    if last.to_period("M") != m.index[-1]:
        for k in out:
            value = (results.benchmark if k == "benchmark" else results.approaches[k].run).value
            out.loc[last.year, k] = value.iloc[-1] / value[value.index < f"{last.year}-01-01"].iloc[-1] - 1.0
    return out


def as_of(data: Dataset, when: pd.Timestamp) -> Results:
    """The whole run as it would have come out on an earlier day."""
    market = data.market
    keep = market.dates <= when
    cut = Market(market.funds[keep], market.bills[keep], market.mix)
    return run(replace(data, market=cut, sectors=data.sectors[data.sectors.index <= when]))


def since(results: Results, when: pd.Timestamp) -> pd.Series:
    """Each approach's return since the close of a date."""
    out = {}
    for k in [*results.approaches, "benchmark"]:
        value = (results.benchmark if k == "benchmark" else results.approaches[k].run).value
        start = value[value.index <= when]
        out[k] = float(value.iloc[-1] / start.iloc[-1] - 1.0) if len(start) else np.nan
    return pd.Series(out)


def since_launch(results: Results) -> pd.Series:
    return since(results, LAUNCH)


def settings(data: Dataset, results: Results, keys: list[str]) -> pd.DataFrame:
    """The annual return of each approach with one of the project's own
    settings changed: the estimation window, the trading cost and the
    sector limit. Same months for every window."""
    same = {"reuse": results}
    runs = {
        "As reported": results,
        "2 years": run(data, window=504),
        "4 years": run(data, window=1008),
        "5 years": run(data, window=1260),
        "No cost": run(data, cost=0.0, **same),
        "0.30% cost": run(data, cost=0.0030, **same),
        "3 points": run(data, sector_limit=0.03, **same),
        "10 points": run(data, sector_limit=0.10, **same),
    }
    start = max(r.monthly.index[0] for r in runs.values())
    table = pd.DataFrame({
        name: {k: annualize(total_return(r.monthly.loc[start:, k]), len(r.monthly.loc[start:]) / 12) for k in keys}
        for name, r in runs.items()
    })
    table.attrs["start"] = start
    return table


def break_even_cost(results: Results, key: str) -> float:
    """The trading cost, as a share of the value traded, that would bring the
    approach's return down to the benchmark's."""
    r = results.approaches[key].run
    years = len(results.monthly) / 12
    traded = r.trades["turnover"].sum() / years
    gap = results.table.loc[key, "annual_return"] - results.table.loc["benchmark", "annual_return"]
    return float(COST + gap / traded) if traded > 0 else float("nan")


def look_through(results: Results, weights, side: dict, sectors=None) -> dict[str, pd.Series]:
    """What the class weights hold inside, as shares of the whole portfolio:
    bonds by type, equities by sector and by region. `sectors` is the split
    of the sector tilts; without it the world fund's own is used."""
    w = np.asarray(weights, dtype=float)
    split = results.data.sectors.iloc[-1] if sectors is None else pd.Series(sectors, index=list(SECTORS))
    return {
        "bonds": pd.Series(w[1] * results.data.market.mix, index=list(BOND_FUNDS)),
        "sectors": w[0] * split[split > 0].sort_values(ascending=False),
        "regions": w[0] * side["regions"].sort_values(ascending=False),
    }


def class_history(results: Results, key: str) -> pd.DataFrame:
    """An approach's class weights at the end of every month."""
    r = results.approaches[key].run
    frame = pd.DataFrame(r.class_weights(), index=r.value.index, columns=list(CLASSES))
    return frame.groupby(frame.index.to_period("M")).last()


def brinson_year(results: Results, key: str, year: int) -> dict:
    """The two Brinson models side by side for one calendar year, from the
    average weights and the year's returns by class."""
    r = results.approaches[key].run
    frame = pd.DataFrame(r.class_weights(), index=r.value.index)
    base = pd.DataFrame(results.benchmark.class_weights(), index=r.value.index)
    w, wb = frame[frame.index.year == year].mean().to_numpy(), base[base.index.year == year].mean().to_numpy()
    classes = results.data.market.classes
    returns = (1.0 + classes[classes.index.year == year]).prod().to_numpy() - 1.0
    return {
        "key": key,
        "year": year,
        "bhb": attribution.brinson_hood_beebower(w, wb, returns, returns)["allocation"],
        "bf": attribution.brinson_fachler(w, wb, returns, returns)["allocation"],
        "weights": w,
        "benchmark": wb,
        "returns": returns,
    }


# ---------------------------------------------------------------------------
# All of it
# ---------------------------------------------------------------------------


@dataclass
class Answers:
    """One field per table or figure in the report."""

    before: Results  # the same run a month earlier
    offers: dict[str, Prospect]
    funds: pd.DataFrame
    study: pd.DataFrame
    expected: pd.DataFrame
    aversion: pd.DataFrame
    steadier: pd.DataFrame
    goals: dict[str, pd.DataFrame]
    wealth: dict[str, pd.DataFrame]
    savers: pd.DataFrame
    drift: pd.DataFrame
    size: tuple[pd.Timestamp, float]
    budget: pd.DataFrame
    volatility: dict[str, float]
    path: pd.DataFrame
    var: pd.DataFrame
    var_check: dict[str, float]
    stress: pd.DataFrame
    rebalancing: pd.DataFrame
    corridors: pd.DataFrame
    correlations: pd.DataFrame
    tilt_var: dict[str, float]
    bills: dict[str, float]
    same_risk: dict
    by_age: pd.DataFrame
    doubling: pd.DataFrame
    ways: dict[str, float]
    last_month: dict
    by_factor: pd.DataFrame
    brinson: dict
    with_active: dict
    sources: pd.DataFrame
    neutral: pd.Series
    sector_test: dict[str, float]
    skill: pd.DataFrame
    law: dict[str, float]
    exposures: pd.DataFrame
    style: dict[str, pd.DataFrame]
    years: pd.DataFrame
    launch: pd.Series
    settings: pd.DataFrame
    look: dict[str, pd.Series]


def followable(results: Results) -> list[str]:
    """The approaches that could have been followed at the time. The long-term
    mixes are built on today's assumptions, so they are left out."""
    return [k for k, a in results.approaches.items() if a.kind != "Long-term"]


def answer(results: Results, side: dict, data_folder) -> Answers:
    """Every question above, on one run."""
    data = results.data
    neutral = neutral_sectors(results)
    rules = [k for k in followable(results) if results.approaches[k].kind != "Policy"]
    last_year = int(results.monthly.index[-1].year) - (results.monthly.index[-1].month < 12)
    best_rule = results.table.loc[rules, "information_ratio"].astype(float).idxmax()
    main = [
        "sixty_forty",
        "long_return",
        "long_risk",
        "adaptive_return",
        "adaptive_sharpe",
        "tilts",
        "trend",
        "sectors",
        "ladder",
        "insurance",
        "leader",
    ]
    fixed = ["cerbt1", "cerbt2", "cerbt3", "sixty_forty", "long_return", "long_sharpe", "long_risk", "long_parity"]
    return Answers(
        before=as_of(data, results.dates[-1] - pd.DateOffset(months=1)),
        offers={k: prospect(results, a.today) for k, a in results.approaches.items()},
        funds=fund_check(data_folder, data),
        study=study_check(data_folder),
        expected=expected(results, side),
        aversion=by_risk_aversion(results),
        steadier=steadier(results),
        goals=goal_table(results),
        wealth=wealth(results, fixed),
        savers=savers(results, ["cerbt1", "sixty_forty", "long_return", "adaptive_return", "trend", "ladder"]),
        drift=drift(results, data_folder),
        size=size(data_folder),
        budget=risk_budget(results),
        volatility=volatility_now(results),
        path=volatility_path(results),
        var=value_at_risk(results),
        var_check=var_check(results),
        stress=stress(
            results, ["cerbt1", "sixty_forty", "long_return", "long_risk", "tilts", "trend", "ladder", "insurance"]
        ),
        rebalancing=rebalancing(results),
        corridors=corridors(results),
        correlations=correlations(results),
        tilt_var=var_of_the_tilts(results),
        bills=bill_yields(results),
        same_risk=same_risk(results),
        by_age=by_age(results),
        doubling=doubling(results, ["cerbt1", "sixty_forty", "long_return", "long_sharpe", "long_risk"]),
        ways=many_ways(results, side["dividends"]),
        last_month=last_month(results),
        by_factor=month_by_factor(results, ["cerbt1", *rules]),
        brinson=brinson_year(results, "leader", last_year),
        with_active=with_active(results, best_rule),
        sources=sources_of_return(results),
        neutral=neutral,
        sector_test=sector_test(results, neutral),
        skill=skill(results, followable(results)),
        law=law(results),
        exposures=exposures(results, ["cerbt1", *rules]),
        style={k: style(results, k) for k in ("cerbt1", "leader")},
        years=by_year(results, main),
        launch=since_launch(results),
        settings=settings(data, results, ["cerbt1", *rules]),
        look=look_through(results, data.policies[1].target, side),
    )
