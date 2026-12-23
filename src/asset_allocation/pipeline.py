"""One run: from the data to every number in the report."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import attribution, measures, rebalance
from .dynamic import Insurance, Ladder, ewma_covariances
from .engine import Run, on_schedule, simulate
from .inputs import N, WINDOW, History, Inputs
from .leader import Leader, follow
from .market import CORE, Market, collapse, expand, mix_returns
from .policy import CLASSES, Assumptions, Policy
from .sectors import LIMIT, sector_split
from .strategic import GOALS, adaptive, long_term, refreshed, reshape
from .tactical import Tilt, tilts, trend

COST = 0.0010  # of the value traded
LAUNCH = pd.Timestamp("2026-12-22")  # the rules have not changed since


@dataclass
class Dataset:
    """Everything a run reads."""

    market: Market
    policies: dict[int, Policy]
    board: Assumptions
    limits: tuple[np.ndarray, np.ndarray]
    sectors: pd.DataFrame
    prices: pd.Series  # consumer price index, by month
    required: float  # the board's expected net return for Strategy 1
    board_risk: float  # and its expected volatility


@dataclass
class Approach:
    """One way to set the weights.

    today: class weights the rule asks for on the last day of data.
    held: class weights after the last trade, moved by prices since."""

    key: str
    name: str
    kind: str
    run: Run
    today: np.ndarray
    sectors: np.ndarray | None = None

    @property
    def held(self) -> np.ndarray:
        return collapse(self.run.weights[-1])


KINDS = ("Policy", "Long-term", "Adaptive", "Tactical", "Dynamic", "Leader")


@dataclass
class Results:
    data: Dataset
    history: History
    first: int
    ends: np.ndarray
    approaches: dict[str, Approach]
    benchmark: Run
    monthly: pd.DataFrame
    cash: pd.Series
    table: pd.DataFrame
    known: dict[int, Inputs]
    leader: Leader
    ladder: Ladder
    tilt: Tilt
    trend_gap: np.ndarray
    sector: tuple[np.ndarray, np.ndarray, np.ndarray]
    outlook: dict[int, np.ndarray] = field(default_factory=dict)
    inflation: float = 0.0
    tilt_log: dict[int, Tilt] = field(default_factory=dict)
    solved: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.data.market.dates

    @property
    def last(self) -> int:
        return len(self.dates) - 1

    @property
    def record(self) -> pd.DatetimeIndex:
        return self.dates[self.first :]


def benchmark_run(market: Market, first: int, weights: np.ndarray) -> Run:
    """The policy benchmark: fund weights reset at every month end's close,
    with no cost and no delay, as an index is."""
    returns, ends = market.funds.to_numpy(), set(market.month_ends().tolist())
    n = len(market.dates)
    held, value = weights.copy(), 1.0
    values, kept = np.empty(n - first), np.empty((n - first, len(weights)))
    for t in range(first, n):
        if t > first:
            grown = held * (1.0 + returns[t])
            value *= grown.sum()
            held = grown / grown.sum()
        if t in ends:
            held = weights.copy()
        values[t - first], kept[t - first] = value, held
    return Run(
        pd.Series(values, index=market.dates[first:]),
        kept,
        pd.DataFrame({"turnover": [], "cost": []}, dtype=float),
        None,
    )


def outlook(data: Dataset, day: int, horizon: int) -> np.ndarray:
    """The board's compound returns brought up to a day, for six classes."""
    market = data.market
    since = market.dates > data.board.as_of
    since &= np.arange(len(market.dates)) <= day
    growth = (1.0 + market.classes[since]).prod().to_numpy()
    elapsed = max((market.dates[day] - data.board.as_of).days / 365.25, 0.0)
    return refreshed(data.board, horizon, elapsed, growth)


def scenarios(data: Dataset, day: int, compound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(arithmetic means a year, monthly scenarios less cash) for the board's
    outlook: every month since the funds began, rescaled to its means and
    volatilities."""
    average = data.board.average(compound)
    by_month = (1.0 + data.market.classes.iloc[: day + 1]).groupby(
        data.market.dates[: day + 1].to_period("M")
    ).prod() - 1.0
    months = by_month.iloc[1:-1, :N].to_numpy()
    sigma = data.board.volatility[:N] / np.sqrt(12)
    return average, reshape(months, (average[:N] - average[N]) / 12, sigma)


def run(
    data: Dataset, cost: float = COST, window: int = WINDOW, sector_limit: float = LIMIT, reuse: Results | None = None
) -> Results:
    """Every approach, simulated and measured. `reuse` takes the estimates and
    monthly solutions of an earlier run on the same data and window, for runs
    that only change the cost or the sector limit."""
    market, policy = data.market, data.policies[1]
    if reuse is not None and (reuse.data is not data or reuse.history.window != window):
        raise ValueError("a run can only reuse one with the same data and window")
    history = reuse.history if reuse else History(market, window)
    ends = market.month_ends()
    first = int(ends[ends >= history.first_day() + 1][0])
    returns, dates, mix = market.funds.to_numpy(), market.dates, market.mix
    last = len(dates) - 1
    decisions = [int(t) for t in ends if t >= first]
    low, high = data.limits
    neutral = expand(policy.target, mix)

    # What was known at the start, at every month end and today.
    known = reuse.known if reuse else {t: history.at(t, policy.target) for t in sorted({first - 1, *decisions, last})}
    solved = (
        reuse.solved if reuse else {goal: {t: adaptive(goal, k, low, high) for t, k in known.items()} for goal in GOALS}
    )

    def go(start: np.ndarray, plan) -> Run:
        return simulate(returns, dates, first, start, plan, cost)

    def scheduled(target) -> Run:
        """A rule that is worked out again at every month end."""
        return go(target(first - 1), on_schedule({t: target(t) for t in decisions}))

    approaches: dict[str, Approach] = {}

    def add(key: str, name: str, kind: str, run_: Run, today: np.ndarray, sectors=None) -> None:
        approaches[key] = Approach(key, name, kind, run_, np.asarray(today, dtype=float), sectors)

    monthly = set(decisions)

    def fixed(key: str, name: str, kind: str, weights) -> None:
        w = np.asarray(weights, dtype=float)
        add(key, name, kind, go(expand(w, mix), rebalance.calendar(expand(w, mix), monthly)), w)

    # The trust's strategies and two rules of thumb.
    for number, p in data.policies.items():
        fixed(f"cerbt{number}", p.name, "Policy", p.target)
    fixed("sixty_forty", "60/40 mix", "Policy", [0.6, 0.4, 0, 0, 0, 0])
    fixed("equal", "Equal weights", "Policy", [*np.full(N, 1.0 / N), 0])

    # Long-term mixes on the board's assumptions, brought up to today.
    views = {h: outlook(data, last, h) for h in data.board.compound}
    average, months = scenarios(data, last, views[20])
    for goal, name in GOALS.items():
        fixed(
            f"long_{goal}",
            name,
            "Long-term",
            long_term(goal, average, data.board.cov, months, policy.target, low, high),
        )

    # The same goals on the last three years of prices, worked out every month.
    for goal, name in GOALS.items():
        chosen = solved[goal]
        add(f"adaptive_{goal}", name, "Adaptive", scheduled(lambda t, c=chosen: expand(c[t], mix)), chosen[last])

    # Tactical.
    log = reuse.tilt_log if reuse else {t: tilts(history, k, policy) for t, k in known.items()}
    add("tilts", "Tactical tilts", "Tactical", scheduled(lambda t: expand(log[t].weights, mix)), log[last].weights)
    gaps = {t: trend(history, t, ends, policy) for t in known}
    add("trend", "Trend following", "Tactical", scheduled(lambda t: expand(gaps[t][1], mix)), gaps[last][1])
    splits = {t: sector_split(market, data.sectors, t, sector_limit) for t in known}
    add(
        "sectors",
        "Sector tilts",
        "Tactical",
        scheduled(lambda t: expand(policy.target, mix, splits[t][2] if splits[t] else None)),
        policy.target,
        splits[last][2],
    )

    # Dynamic.
    ladder = Ladder(ewma_covariances(history.classes), data.policies, data.board_risk, mix)
    add(
        "ladder",
        "Risk ladder",
        "Dynamic",
        go(expand(ladder.weights(first - 1), mix), ladder.plan),
        ladder.weights(last),
    )
    insurance = Insurance(policy, mix)
    insured = go(neutral, insurance.plan)
    add(
        "insurance",
        "Portfolio insurance",
        "Dynamic",
        insured,
        insurance.weights(insurance.exposure(float(insured.value.iloc[-1]), insurance.peak)),
    )

    # The Leader picks from rules that could have been followed at the time,
    # so the long-term mixes built on today's assumptions are left out.
    field_ = {k: a.run for k, a in approaches.items() if a.kind != "Long-term"}
    leader = follow(field_, market.cash.to_numpy()[first:], np.array(decisions) - first, "cerbt1", cost)
    best = approaches[leader.today]
    add("leader", "Leader", "Leader", leader.run, best.today, best.sectors)

    # Results by month.
    benchmark = benchmark_run(market, first, neutral)
    frame = pd.DataFrame({k: measures.monthly_returns(a.run.value) for k, a in approaches.items()})
    frame["benchmark"] = measures.monthly_returns(benchmark.value)
    cash = measures.monthly_returns(
        (1.0 + market.cash.iloc[first:].where(market.cash.index[first:] > dates[first], 0.0)).cumprod()
    )
    years = len(frame) / 12
    inflation = _inflation(data.prices, frame.index)
    rows = {}
    for k in frame:
        traded = measures.yearly_trading(approaches[k].run.trades, years) if k in approaches else (0.0, 0.0)
        rows[k] = measures.measure(frame[k], frame["benchmark"], cash, inflation, data.required, *traded)
    return Results(
        data=data,
        history=history,
        first=first,
        ends=ends,
        approaches=approaches,
        benchmark=benchmark,
        monthly=frame,
        cash=cash,
        table=pd.DataFrame(rows).T,
        known=known,
        leader=leader,
        ladder=ladder,
        tilt=log[last],
        trend_gap=gaps[last][0],
        sector=splits[last],
        outlook=views,
        inflation=inflation,
        tilt_log=log,
        solved=solved,
    )


def _inflation(prices: pd.Series, months: pd.PeriodIndex) -> float:
    """The change in consumer prices a year, from the month before the record
    starts to the last month published."""
    known = prices[(prices.index >= months[0] - 1) & (prices.index <= months[-1])].dropna()
    return float((known.iloc[-1] / known.iloc[0]) ** (12.0 / (len(known) - 1)) - 1.0)


# ---------------------------------------------------------------------------
# Where the active return came from
# ---------------------------------------------------------------------------


def explain(results: Results, key: str) -> dict[str, np.ndarray | float]:
    """Brinson-Fachler effects against the policy benchmark, worked out every
    day from the weights at the close before and linked with Carino's
    factors, so they add up to the active return over the whole record.
    Selection is what the holdings inside a class earned against the
    benchmark's fund: the sector funds, or a bond mix that has drifted."""
    market, approach = results.data.market, results.approaches[key]
    funds = market.funds.to_numpy()[results.first + 1 :]
    held, base = approach.run.weights[:-1], results.benchmark.weights[:-1]
    members = np.array([collapse(row) for row in np.eye(funds.shape[1])])

    def by_class(weights):
        w = weights @ members
        r = (weights * funds) @ members
        return w, np.divide(r, w, out=np.zeros_like(r), where=w > 1e-12)

    wp, rp = by_class(held)
    wb, rb = by_class(base)
    rb = np.where(wb > 1e-12, rb, market.classes.to_numpy()[results.first + 1 :])
    rp = np.where(wp > 1e-12, rp, rb)
    total_b = (wb * rb).sum(axis=1, keepdims=True)
    gross = (held * funds).sum(axis=1)
    net = approach.run.value.pct_change().to_numpy()[1:]
    bench = results.benchmark.value.pct_change().to_numpy()[1:]
    effects = np.hstack([(wp - wb) * (rb - total_b), wb * (rp - rb) + (wp - wb) * (rp - rb), (net - gross)[:, None]])
    linked = attribution.link(effects, net, bench)
    k = len(CLASSES)
    return {
        "allocation": linked[:k],
        "selection": linked[k : 2 * k],
        "cost": float(linked[-1]),
        "active": float(np.prod(1 + net) - np.prod(1 + bench)),
    }


def index_returns(market: Market, weights) -> pd.Series:
    """Daily returns of six class weights held as an index, over all the data."""
    funds = expand(weights, market.mix)[: len(CORE)]
    return mix_returns(market.funds[list(CORE)], funds)
