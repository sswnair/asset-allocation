"""The sections of the report. Each function turns one part of the results into
HTML, and its sentences are put together from the numbers of the run, so
they stay true when the prices change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import charts, chooser
from .analysis import INTEGRATION, LONG, Answers, break_even_cost, class_history, followable, prospect
from .dynamic import DECAY, FLOOR, MULTIPLE
from .inputs import N
from .market import ALL
from .measures import MEASURES
from .pipeline import COST, LAUNCH, Results
from .policy import CLASSES, RISKY
from .sectors import LIMIT, SECTORS
from .tactical import RISK_AVERSION, SKILL, TREND_MONTHS
from .text import (
    FORMATS,
    KIND_NAMES,
    billions,
    count,
    day,
    esc,
    finite,
    label,
    listed,
    lower,
    mix,
    money,
    month,
    moves,
    number,
    pct,
    points,
    points_word,
    the,
)

# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def kpi(name: str, value: str, detail: str) -> str:
    parts = (("label", name), ("value", value), ("detail", detail))
    return '<div class="kpi">' + "".join(f'<div class="{k}">{esc(v)}</div>' for k, v in parts) + "</div>"


def shade(x, full: float) -> str:
    """A cell background: blue above zero and red below, darker toward `full`."""
    if not finite(x) or abs(x) < 1e-9:
        return ""
    return f' style="background:rgba(var(--{"up" if x > 0 else "down"}),{min(abs(x) / full, 1.0) * 0.45:.2f})"'


def table(columns, rows, text_columns=(), tall: bool = False, dense: bool = False) -> str:
    """rows hold plain values, or (value, style) pairs for shaded cells. The
    first cell of a row is its heading."""

    def cell(c, i: int) -> str:
        value, style = c if isinstance(c, tuple) else (c, "")
        kind = ' class="text"' if i in text_columns else ""
        return f"<td{kind}{style}>{esc(value)}</td>"

    head = "".join(
        f'<th scope="col"{" class=text" if i in text_columns else ""}>{esc(c)}</th>' for i, c in enumerate(columns)
    )
    body = "".join(
        f'<tr><th scope="row">{esc(row[0])}</th>' + "".join(cell(c, i + 1) for i, c in enumerate(row[1:])) + "</tr>"
        for row in rows
    )
    kind = " ".join(name for name, on in (("scroll", True), ("tall", tall), ("dense", dense)) if on)
    return f'<div class="{kind}"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def gap_words(x: float, digits: int = 1) -> str:
    """'0.4 points a year more than' or '2.8 points a year less than'."""
    if abs(round(x * 100, digits)) < 10**-digits:
        return "the same as"
    return f"{points_word(abs(x), digits)} a year {'more' if x > 0 else 'less'} than"


def significance(t: float) -> str:
    return "too small to tell from luck" if abs(t) < 2 else "more than luck alone usually gives"


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def top(r: Results, side: dict, a: Answers) -> str:
    """The title, what the project is, how current the data is, and five headline cards."""
    t, names = r.table.drop(index="benchmark"), {k: label(x) for k, x in r.approaches.items()}
    today = {k: x.today for k, x in r.approaches.items()}
    start = month(r.monthly.index[0])
    cards = []
    for title, column, best, text in (
        ("Highest return a year", "annual_return", "idxmax", lambda k: pct(t.loc[k, "annual_return"])),
        ("Lowest volatility", "volatility", "idxmin", lambda k: pct(t.loc[k, "volatility"])),
        ("Best Sharpe ratio", "sharpe", "idxmax", lambda k: number(t.loc[k, "sharpe"])),
        ("Smallest worst fall", "max_drawdown", "idxmin", lambda k: pct(t.loc[k, "max_drawdown"])),
    ):
        k = getattr(t[column].astype(float), best)()
        cards.append(kpi(title, text(k), f"{names[k]}. Now {mix(today[k], CLASSES)}."))
    b = r.table.loc["benchmark"]
    cards.append(
        kpi(
            "The trust's policy, return a year",
            pct(b["annual_return"]),
            f"For comparison: volatility {pct(b['volatility'])}, Sharpe ratio {number(b['sharpe'])}, worst fall"
            f" {pct(b['max_drawdown'])}.",
        )
    )
    when, dollars = a.size
    late = side["late"]
    note = ""
    if len(late):
        listed_ = listed([f"{x.fund} ({pct(x.income)})" for x in late.itertuples()])
        one = len(late) == 1
        note = (
            f'<p class="note warn">Yahoo Finance shows no dividend yet this month for {esc(listed_)}, which usually'
            f' {"pays" if one else "pay"} about that much by now. If {"it is" if one else "they are"} only late, the'
            f' latest returns of the approaches that hold {"it" if one else "them"} are too low by as much.</p>'
        )
    return f"""<header><h1>Asset allocation on live prices</h1>
<p>{len(r.approaches)} ways to split money between equities, bonds, TIPS, REITs, commodities and cash, with the
weights each one asks for today and its record since {start}, after trading costs. The weights are worked out again
from the latest prices on every run.</p>
<p>The real case is Strategy 1 of the California Employers' Retiree Benefit Trust (CERBT): {billions(dollars)} on
{day(when)}, managed by CalPERS for public employers that set money aside for retiree health care. Its targets, its
limits, its bond benchmark and its board's return assumptions are the starting point for everything here.</p>
<p class="muted">Prices to the close of {day(side['prices'])}. Treasury bill rate of {day(side['bills'])}. Sector
weights of {day(side['sectors'])}. Consumer prices for {month(side['consumer_prices'])}. CalPERS' assumptions of
{day(r.data.board.as_of)}, adjusted for prices since. Returns are in US dollars, before tax. This is a research
project, not investment advice.</p>{note}</header>
<div class="kpis">{''.join(cards)}</div><p class="note">Records since {start}, after costs. "Now" is what each
approach asks for today. The long-term mixes are built on today's assumptions, so their record is that of today's
mix held since then.</p>"""


def contents(sections: list[tuple[str, str]]) -> str:
    """Links to the sections."""
    return (
        '<nav aria-label="Contents">'
        + " ".join(f'<a href="#{k}">{i}. {esc(title)}</a>' for i, (k, title) in enumerate(sections, 1))
        + "</nav>"
    )


def changed(r: Results, a: Answers) -> str:
    """The approaches that ask for something else than a month ago."""
    rows = []
    for k, x in r.approaches.items():
        then = a.before.approaches[k]
        what = moves(x.today, then.today, CLASSES)
        if not what and x.sectors is not None and then.sectors is not None and k != "leader":
            inside = moves(x.sectors, then.sectors, SECTORS)
            what = f"inside equities: {inside}" if inside else ""
        if k == "leader" and r.leader.today != a.before.leader.today:
            what = (
                f"from {label(a.before.approaches[a.before.leader.today])} to {label(r.approaches[r.leader.today])}:"
                f" {what}"
            )
        if what:
            rows.append((float(np.abs(x.today - then.today).sum()), [label(x), KIND_NAMES[x.kind], what]))
    same = len(r.approaches) - len(rows)
    text = (
        f"<p>Points of the portfolio, for every approach that moved a class by at least one point. The other {same} are"
        " where they were.</p>"
        if rows
        else "<p>No approach moved a class by a point or more.</p>"
    )
    return f"<h3>What changed since {day(a.before.dates[-1])}</h3>{text}" + (
        table(
            ["Approach", "Kind", "Moves, in points"],
            [x for _, x in sorted(rows, key=lambda x: -x[0])],
            text_columns=(1, 2),
        )
        if rows
        else ""
    )


def choose(r: Results, a: Answers, data: dict) -> str:
    """The chooser, the kinds of strategy, and what changed in the last month."""
    kinds = {
        "Strategic, policy": "The trust's three strategies and two rules of thumb. The targets never change.",
        "Strategic, long-term": (
            "The best mix for each goal on the board's 20-year assumptions, inside the limits of the 2026 study."
            " They move slowly, as prices change what is left to earn."
        ),
        "Dynamic, adaptive": "The same goals on the last three years of prices, worked out again at every month end.",
        "Tactical": "Short-term moves around the policy: momentum tilts, trend following and sector tilts.",
        "Dynamic, risk control": "Rules that hold less risk when markets are rough or when the portfolio has fallen.",
        "Leader": "Holds whichever rule has done best lately.",
    }
    return (
        "<p>Pick what matters most, set limits, and leave out the kinds of strategy that do not suit you. Click an"
        " approach to see its funds, what it held, and every measure.</p>"
        + chooser.section(r, data)
        + '<details class="numbers"><summary>What the kinds of strategy are</summary>'
        + table(["Kind", "What it does"], [[k, v] for k, v in kinds.items()], text_columns=(1,))
        + "</details>"
        + changed(r, a)
    )


def risk_level(r: Results, a: Answers, data: dict) -> str:
    """The frontier slider, the frontiers, and the best mix by risk aversion."""
    names = {
        "cerbt1": ("Strategy 1", "below"),
        "cerbt3": ("Strategy 3", "below"),
        "sixty_forty": ("60/40", "above"),
        "equal": ("Equal weights", "below"),
        "long_parity": ("Equal risk", "below"),
        "long_sharpe": ("Maximum Sharpe", "right"),
        "long_return": ("Maximum return", "below"),
        "long_risk": ("Minimum risk", "left"),
    }
    out = [
        (
            "<p>An efficient frontier gives the highest expected return for each level of risk. Move the slider to pick"
            " a point on it. Expected returns and volatilities are the board's, adjusted for prices since they were"
            " set. The shorter the horizon, the more one year of prices changes what is left to earn.</p>"
        ),
        chooser.explorer(data),
    ]
    for h, curves in data["curves"].items():
        lines = [
            {"name": chooser.LIMIT_NAMES[k], "x": [p[0] for p in c], "y": [p[1] for p in c], "slot": i + 1}
            for i, (k, c) in enumerate(curves.items())
        ]
        dots = []
        for k, (short, side_) in names.items():
            o = a.offers[k] if h == str(LONG) else prospect(r, r.approaches[k].today, int(h))
            dots.append({"name": label(r.approaches[k]), "short": short, "x": o.sigma, "y": o.compound, "side": side_})
        chart = charts.xy_chart(
            f"frontier-{h}",
            f"Efficient frontiers on the assumptions for the next {h} years",
            "Compound return a year against volatility. The dots are approaches with today's weights.",
            lines,
            dots,
            lambda x: pct(x, 0),
            lambda x: pct(x, 1),
            "Expected volatility",
            "Expected return a year",
            extra='<circle class="here" r="7" cx="-20" cy="-20"/>',
        )
        out.append(f'<div class="horizon" data-h="{h}"{"" if h == str(LONG) else " hidden"}>{chart}</div>')
    own, study = dict(zip(CLASSES, r.data.policies[1].low)), dict(zip(RISKY, r.data.limits[0]))
    floors = [c for c in RISKY if study[c] > own[c]]
    if floors:
        out.append(
            "<p>The study's limits leave equities and bonds free, but"
            f" {listed([f'{lower(c)} cannot go below {pct(study[c], 0)}' for c in floors])}. The trust's own let"
            f" {'them' if len(floors) > 1 else 'it'} go lower, so its line can be higher where the two overlap.</p>"
        )
    k = a.same_risk
    gain = k["frontier"] - k["own"]
    close = (
        "sits almost on the frontier" if gain < 0.0005 else f"gives up {points_word(gain, 2)} a year to the frontier"
    )
    rest = "borrow the extra at the bill rate" if k["share"] > 1 else "keep the rest in Treasury bills"
    out.append(
        f"<p>Strategy 1 {close}. The best mix with its volatility of {pct(k['sigma'])}, inside the study's limits, is"
        f" {mix(k['weights'], RISKY)}, expected to earn {pct(k['frontier'], 2)} a year against {pct(k['own'], 2)}. The"
        f" capital allocation line offers another way to that risk: put {pct(k['share'], 0)} of the money in the"
        f" maximum Sharpe mix, {rest}, and expect {pct(k['line'], 2)}. The trust's targets add up to 100%, with no"
        " borrowing.</p>"
    )
    s = a.steadier
    aversion = a.aversion
    rows = [
        [f"{k:g}", *(pct(x[c], 0) for c in RISKY), pct(x["compound"]), pct(x["sigma"]), pct(x["risky_share"], 0)]
        for k, x in aversion.iterrows()
    ]
    out.append(
        "<h3>By risk aversion</h3><p>Utility is the expected return less half the risk aversion times the variance. An"
        " investor with a risk aversion of 2 is bold, one with 8 is careful. The last column answers the same question"
        " with two funds, the maximum Sharpe mix and Treasury bills. Above 100% the investor would borrow.</p>"
    )
    out.append(table(["Risk aversion", *RISKY, "Expected return", "Volatility", "In the maximum Sharpe mix"], rows))
    ages = listed([
        f"{pct(x['equities'], 0)}{' in equities' if i == 0 else ''} at {age}"
        for i, (age, x) in enumerate(a.by_age.iterrows())
    ])
    known = a.by_age["aversion"].dropna()
    match = (
        f" On this frontier, those shares belong to investors with a risk aversion between {number(known.min(), 1)} and"
        f" {number(known.max(), 1)}, all of them bold."
        if len(known) and known.max() < 2
        else ""
    )
    out.append(f"<p>A rule of thumb for savers, 120 less your age, puts {ages}.{match}</p>")
    out.append(
        "<p>Optimizers react strongly to small errors in their inputs. Averaging the maximum Sharpe mixes from 500"
        f" simulated sets of inputs gives a steadier one: {mix(s['resampled'], RISKY)}, against {mix(s['once'], RISKY)}"
        " from the single best estimate.</p>"
    )
    return "".join(out)


def strategic(r: Results, a: Answers, side: dict) -> str:
    """The trust's targets and ranges, and what each class may earn."""
    d, e, p = a.drift, a.expected, r.data.policies[1]
    held_on = d.attrs["as_of"]
    rows = [
        {
            "name": c,
            "low": x["low"],
            "high": x["high"],
            "target": x["target"],
            "value": x["today"],
            "before": x["published"],
        }
        for c, x in d.iterrows()
    ]
    outside = [lower(c) for c in d.index[d["breach"]]]
    state = (
        f"{listed(outside)} would now be outside the range and would be traded back"
        if outside
        else "every class would still be inside its range, so no trade is needed"
    )
    moved = (d["today"] - d["published"]).astype(float)
    big = moved.abs().idxmax()
    out = [
        (
            "<p>The board sets a target for each asset class and a range around it. If nobody had traded since"
            f" {day(held_on)}, the last holdings CalPERS published, prices alone would have moved {lower(big)} from"
            f" {pct(d.loc[big, 'published'])} to {pct(d.loc[big, 'today'])} of Strategy 1, and {state}.</p>"
        ),
        charts.range_chart(
            "policy",
            "Strategy 1 against its targets and ranges",
            f"Share of the portfolio: the holdings of {day(held_on)} and the same holdings at today's prices.",
            rows,
            lambda x: pct(x, 0) if round(x * 100, 6) == round(x * 100) else pct(x),
            "Asset class",
            "At today's prices",
            f"Published, {day(held_on)}",
        ),
    ]
    series = [
        {"name": f"The board's, {day(r.data.board.as_of)}", "y": list(e["board_20"]), "slot": 1, "hollow": True},
        {"name": "Adjusted for prices since", "y": list(e["today_20"]), "slot": 1},
        {"name": "Implied by the trust's weights", "y": list(e["implied"]), "slot": 2},
        {"name": f"Earned since {r.data.market.dates[0]:%B %Y}", "y": list(e["past"]), "slot": 3},
    ]
    since = e.attrs["since"]
    change = (e["today_20"] - e["board_20"]).astype(float)
    most = change.abs().idxmax()
    out.append(
        f"<h3>What each class may earn</h3><p>The board's assumptions are for 20 years from {day(r.data.board.as_of)}."
        " This project keeps them current with one rule: the value they imply in 20 years still stands, so a class"
        " that has run ahead has less left to earn, and one that has fallen has more. The largest change is in"
        f" {lower(most)}, which returned {pct(since[most])} since then. That leaves {pct(e.loc[most, 'today_20'])} a"
        f" year of the {pct(e.loc[most, 'board_20'])} assumed. Equities returned {pct(since['Equities'])} and are left"
        f" with {pct(e.loc['Equities', 'today_20'])}.</p>"
    )
    out.append(
        charts.dot_chart(
            "expected",
            "Expected compound return a year, by asset class",
            "Over 20 years, next to what the funds have earned.",
            list(CLASSES),
            series,
            lambda x: pct(x, 1),
            "Asset class",
            connect=False,
        )
    )
    bills, cash = a.bills, r.data.board.compound[LONG][N]
    out.append(
        f"<p>Cash pays {'more' if bills['effective'] > cash else 'less'} today than the {pct(cash)} the board assumes"
        f" for the long run. Three-month Treasury bills are quoted at {pct(bills['discount'], 2)} on a bank discount"
        f" basis. That is {pct(bills['money_market'], 2)} as a money market yield, {pct(bills['bond_equivalent'], 2)}"
        f" as a bond equivalent yield and {pct(bills['effective'], 2)} as an effective annual yield.</p>"
    )
    blocks = [side["dividend_yield"], side["breakeven"], side["real_growth"]]
    out.append(
        "<p>Three checks on these numbers. The building blocks of equity returns (Grinold and Kroner) add up to"
        f" {pct(e.attrs['blocks'])}: {pct(blocks[0])} from dividends, {pct(blocks[1])} of inflation priced into"
        f" Treasuries and {pct(blocks[2])} of real growth, the pace of the Congressional Budget Office's potential GDP."
        f" The trust's own weights are the best choice only for someone who expects {pct(e.loc['Equities', 'implied'])}"
        f" from equities and {pct(e.loc['Bonds', 'implied'])} from bonds (reverse optimization, with a risk aversion of"
        f" {number(e.attrs['risk_aversion'], 1)}). And Singer and Terhaar's model, with markets {INTEGRATION:.0%}"
        f" integrated, puts equities at {pct(e.loc['Equities', 'equilibrium'])} and REITs at"
        f" {pct(e.loc['REITs', 'equilibrium'])}.</p>"
    )
    where = {
        "United States": "the United States",
        "Other developed": "other developed markets",
        "Emerging": "emerging markets",
    }
    regions = listed([f"{pct(w / p.target[0], 0)} in {where[n]}" for n, w in a.look["regions"].items()])
    bonds = listed([f"{pct(w / p.target[1], 0)} {lower(n)}" for n, w in a.look["bonds"].items()])
    out.append(
        f"<h3>Inside the classes</h3><p>Strategy 1's equities are world equities, now {regions}. The bonds follow the"
        f" trust's own benchmark: {bonds}.</p>"
    )
    return "".join(out)


def tactical(r: Results, a: Answers) -> str:
    """Today's signals and tilts, and what they have been worth."""
    t, p, table_ = r.tilt, r.data.policies[1], r.table
    b = table_.loc["benchmark"]
    trend = r.approaches["trend"].today
    rows = []
    for i, c in enumerate(CLASSES):
        known = i < N
        rows.append([
            c,
            pct(p.target[i], 0),
            pct(r.history.growth(r.last, 252, 21)[i]) if known else "",
            number(t.score[i], 2, True) if known else "",
            pct(t.implied[i]) if known else "",
            pct(t.blended[i]) if known else "",
            (pct(t.weights[i]), shade(t.weights[i] - p.target[i], 0.08)),
            pct(r.trend_gap[i], 1, True) if known else "",
            (pct(trend[i], 0), shade(trend[i] - p.target[i], 0.6)),
        ])
    shift = t.weights - p.target
    up, down = [i for i in np.argsort(-shift) if shift[i] > 0.002], [i for i in np.argsort(shift) if shift[i] < -0.002]
    if up and down:
        said = (
            f"Today the tilts have an active share of {pct(a.law['active_share'], 0)}. They hold"
            f" {listed([f'{points_word(shift[i])} more {lower(CLASSES[i])}' for i in up])} than the policy, and"
            f" {listed([f'{points_word(-shift[i])} less {lower(CLASSES[i])}' for i in down])}."
        )
    else:
        said = "Today the tilts are at the policy weights."
    out_of = [lower(CLASSES[i]) for i in range(N) if r.trend_gap[i] <= 0]
    trend_said = (
        f"The trend rule is out of {listed(out_of)} today and holds bills instead."
        if out_of
        else "Every class trades above its average today, so the trend rule holds the policy weights."
    )
    last = a.last_month
    gave = "added {} to" if last["value"] >= 0 else "took {} off"
    month_said = (
        f"In {month(last['month'])} the tilts {gave.format(points_word(abs(last['value']), 2))} the policy's return."
    )
    bets = [
        f"{points(w, 0, True)} points of {lower(c)} at {pct(x, 1)}"
        for c, w, x in zip(CLASSES, last["active"], last["returns"])
        if abs(w) >= 0.01
    ]
    if bets:
        month_said += f" Value added is each active weight times what its class returned: {listed(bets)}."
    law = a.law
    tilt_gap, trend_gap_ = (
        table_.loc["tilts", "annual_return"] - b["annual_return"],
        table_.loc["trend", "annual_return"] - b["annual_return"],
    )
    skill = (
        "had no measurable skill"
        if abs(law["skill_t"]) < 2
        else ("has had some skill" if law["skill"] > 0 else "has pointed the wrong way")
    )
    shares = pd.DataFrame({k: class_history(r, k)["Equities"] for k in ("tilts", "trend", "ladder", "insurance")})
    chart = charts.line_chart(
        "equity-share",
        "How much each rule held in equities",
        f"Share of the portfolio at each month end. The policy holds {pct(p.target[0], 0)}.",
        list(range(len(shares))),
        [str(m) for m in shares.index],
        [{"name": label(r.approaches[k]), "y": list(shares[k]), "slot": i + 1} for i, k in enumerate(shares)],
        lambda x: pct(x, 0),
        "Month end",
        y_min=0.0,
        end_labels=False,
        tick_labels=_years(shares.index),
        fmt_table=lambda x: pct(x, 1),
    )
    return (
        f"<p>{said} {trend_said}</p>"
        + table(
            [
                "Asset class",
                "Policy",
                "Return, 12 months less the last",
                "Score",
                "Return the policy implies",
                "After blending in the view",
                "Tilts hold",
                f"Price against {TREND_MONTHS}-month average",
                "Trend holds",
            ],
            rows,
        )
        + f'<p class="note">A view is the implied return plus {SKILL:.2f} x volatility x score. The Black-Litterman'
        f" model blends the views with the implied returns, and the optimizer uses a risk aversion of {RISK_AVERSION}"
        " inside the trust's limits.</p>"
        + f"<p>Since {month(r.monthly.index[0])} the tilts returned {pct(table_.loc['tilts', 'annual_return'])} a year"
        f" after costs, {gap_words(tilt_gap)} the policy benchmark. The momentum signal {skill} at ranking the five"
        f" classes: its information coefficient averaged {number(law['skill'], 2)} (t-statistic"
        f" {number(law['skill_t'], 1)}). The limits let {pct(law['transfer'], 0)} of the signal through (the transfer"
        " coefficient), so the fundamental law of active management points to an information ratio of"
        f" {number(law['expected'], 2)}. The realized one was {number(law['realized'], 2)}.</p>"
        + f"<p>{month_said}</p>"
        + f"<p>Trend following returned {pct(table_.loc['trend', 'annual_return'])} a year, {gap_words(trend_gap_)} the"
        f" benchmark. In exchange, its worst fall was {pct(table_.loc['trend', 'max_drawdown'])} against"
        f" {pct(b['max_drawdown'])}.</p>"
        + chart
    )


def _years(index: pd.PeriodIndex) -> list[str]:
    """A label at every second December, for monthly charts."""
    return [str(m.year) if m.month == 12 and m.year % 2 == 0 else "" for m in index]


def dynamic(r: Results, a: Answers) -> str:
    """The risk ladder, portfolio insurance and the volatility they watch."""
    v, path, t = a.volatility, a.path, r.table
    ladder, insurance = r.approaches["ladder"].today, r.approaches["insurance"].today
    step = float(path["step"].iloc[-1])
    where = (
        "all the way up, in Strategy 1"
        if step == 0
        else f"{step:.2f} steps down from Strategy 1, where 1 is Strategy 2, 2 is Strategy 3 and 3 is Treasury bills"
    )
    b = t.loc["benchmark"]
    index = pd.PeriodIndex(path.index, freq="M")
    both = t.loc[["ladder", "insurance"]]
    verdict = (
        "Both rules cut losses and both cost return. "
        if (both["max_drawdown"] < b["max_drawdown"]).all() and (both["annual_return"] < b["annual_return"]).all()
        else ""
    )
    chart = charts.line_chart(
        "expected-volatility",
        "Expected volatility of Strategy 1",
        f"Annual, from an exponentially weighted covariance matrix with a decay of {DECAY}, at each month end.",
        list(range(len(path))),
        [f"{d:%b %Y}" for d in path.index],
        [{"name": "Expected volatility", "y": list(path["volatility"]), "slot": 1}],
        lambda x: pct(x, 0),
        "Month end",
        refs=[{"value": r.data.board_risk, "label": f"Target {pct(r.data.board_risk, 1)}"}],
        y_min=0.0,
        end_labels=False,
        tick_labels=_years(index),
        fmt_table=lambda x: pct(x, 1),
    )
    rows = [
        ["Exponentially weighted, decay 0.94", pct(v["ewma"])],
        [f"Exponentially weighted, decay {DECAY} (the ladder's)", pct(v["ladder"])],
        ["GARCH(1,1), average over the next month", pct(v["garch"])],
        ["GARCH(1,1), long-run level", pct(v["garch_long_run"])],
        ["Last three years", pct(v["three_years"])],
        [f"Since {r.data.market.dates[0]:%B %Y}", pct(v["all"])],
        ["The board's expectation", pct(v["board"])],
    ]
    return (
        f"<p>The ladder now stands {where}: {mix(ladder, CLASSES)}. Strategy 1's expected volatility is"
        f" {pct(path['volatility'].iloc[-1])}, against the {pct(r.data.board_risk, 2)} the board accepted.</p>"
        + f"<p>Portfolio insurance now has {pct(1 - insurance[N], 0)} in Strategy 1 and {pct(insurance[N], 0)} in"
        f" bills. Its floor is {FLOOR:.0%} of its highest value, and it holds {MULTIPLE:.0f} dollars of Strategy 1"
        " for each dollar above the floor.</p>"
        + chart
        + f"<p>{verdict}The ladder earned {pct(t.loc['ladder', 'annual_return'])} a year with a worst fall of"
        f" {pct(t.loc['ladder', 'max_drawdown'])}, and insurance {pct(t.loc['insurance', 'annual_return'])} with"
        f" {pct(t.loc['insurance', 'max_drawdown'])}. The policy benchmark earned {pct(b['annual_return'])} with"
        f" {pct(b['max_drawdown'])}.</p>"
        + "<h3>Seven estimates of Strategy 1's volatility</h3>"
        + table(["Estimate", "Annual volatility"], rows)
        + f'<p class="note">The GARCH model puts a weight of {number(v["alpha"], 2)} on the latest squared return and'
        f' {number(v["beta"], 2)} on the forecast before it.</p>'
    )


def sectors(r: Results, a: Answers) -> str:
    """Sector weights inside the equities, and whether the tilt helped."""
    base, score, tilted = r.sector
    t, b = r.table, r.table.loc["benchmark"]
    order = np.argsort(-base)
    chart = charts.bar_chart(
        "sectors-now",
        "Sector weights inside the equities",
        f"The market's weights and the tilts, which stay within {LIMIT * 100:.0f} points of them.",
        [
            SECTORS[i]
            .replace("Consumer discretionary", "Cons. disc.")
            .replace("Consumer staples", "Staples")
            .replace("Communication", "Comms")
            for i in order
        ],
        [
            {"name": "Market weight", "y": [base[i] for i in order], "slot": 1},
            {"name": "After the tilt", "y": [tilted[i] for i in order], "slot": 2},
        ],
        lambda x: pct(x, 0),
        "Sector",
        value_labels=False,
    )
    rows = [
        [
            SECTORS[i],
            pct(base[i]),
            number(score[i], 2, True),
            (pct(tilted[i]), shade(tilted[i] - base[i], 0.05)),
            points(tilted[i] - base[i], 1, True),
        ]
        for i in order
    ]
    test, whole = a.sector_test, t.loc["sectors", "annual_return"] - b["annual_return"]
    added = f"{points_word(abs(test['tilt']))} a year (t-statistic {number(test['t'], 1)}), {significance(test['t'])}"
    return (
        "<p>Strategy 1 holds the market's sector weights. The sector approach keeps Strategy 1's asset classes and"
        " moves the ten equity sectors toward the ones with stronger 12-month momentum. The trust sets no limits by"
        f" sector, so the {LIMIT * 100:.0f} points are this project's setting. REITs are an asset class of their own"
        " here, so the real estate sector is left out.</p>"
        + chart
        + table(["Sector", "Market weight", "Momentum score", "Tilted weight", "Points from the market"], rows)
        + f"<p>The approach returned {pct(t.loc['sectors', 'annual_return'])} a year, {gap_words(whole)} the policy"
        " benchmark. That is not all due to the tilt, because the sector funds are not the world fund cut into"
        " pieces: they hold only large companies, and few from emerging markets. At plain market weights they"
        f" returned {pct(test['funds'])}, {gap_words(test['funds'] - b['annual_return'])} the benchmark. The tilting"
        f" itself {'added' if test['tilt'] >= 0 else 'cost'} {added}.</p>"
    )


def rebalancing(r: Results, a: Answers) -> str:
    """Nine trading rules on the same targets, and how wide a range should be."""
    t, p = a.rebalancing, r.data.policies[1]
    rows = [
        [
            k,
            pct(x["annual_return"], 2),
            pct(x["volatility"]),
            number(x["sharpe"]),
            pct(x["max_drawdown"]),
            number(x["trades"], 1),
            pct(x["turnover"], 1),
            pct(x["cost"], 3),
            points(x["farthest"]),
        ]
        for k, x in t.iterrows()
    ]
    shares = t.attrs["equities"]
    keep = ["Never", "Every month", "At the trust's limits"]
    chart = charts.line_chart(
        "drift",
        "Equities in Strategy 1 under three trading rules",
        f"Share of the portfolio at each month end. The target is {pct(p.target[0], 0)} and the range"
        f" {pct(p.low[0], 0)} to {pct(p.high[0], 0)}.",
        list(range(len(shares))),
        [str(m) for m in shares.index],
        [{"name": k, "y": list(shares[k]), "slot": i + 1} for i, k in enumerate(keep)],
        lambda x: pct(x, 0),
        "Month end",
        refs=[
            {"value": p.high[0], "label": f"Upper limit {pct(p.high[0], 0)}"},
            {"value": p.low[0], "label": f"Lower limit {pct(p.low[0], 0)}"},
        ],
        tick_labels=_years(shares.index),
        fmt_table=lambda x: pct(x, 1),
        end_labels=False,
    )
    c = a.corridors
    wide = [
        [k, pct(x["volatility"]), number(x["correlation"]), f"{points(x['corridor'])}", f"{points(x['limit'], 0)}"]
        for k, x in c.iterrows()
    ]
    months, limits, never = t.loc["Every month"], t.loc["At the trust's limits"], t.loc["Never"]
    calendar_trades, range_trades = months["trades"] * len(r.monthly) / 12, limits["trades"] * len(r.monthly) / 12
    calm = abs(limits["annual_return"] - months["annual_return"])
    verdict = (
        "The two came out about the same"
        if calm < 0.001
        else (
            f"The range rule returned {points_word(calm, 2)} a year"
            f" {'more' if limits['annual_return'] > months['annual_return'] else 'less'}"
        )
    )
    return (
        "<p>The same targets, Strategy 1's, with nine rules for when to trade back to them. Trading on the calendar at"
        f" every month end took {calendar_trades:.0f} trades since {month(r.monthly.index[0])}. Trading only when a"
        f" class left the trust's range took {range_trades:.0f}. {verdict}, with {pct(limits['turnover'], 1)} of the"
        f" portfolio turned over a year instead of {pct(months['turnover'], 1)}.</p>"
        + table(
            [
                "Rule",
                "Return a year",
                "Volatility",
                "Sharpe ratio",
                "Worst fall",
                "Trades a year",
                "Turnover a year",
                "Cost a year",
                "Farthest equities got from target, points",
            ],
            rows,
        )
        + chart
        + f"<p>Never trading let equities grow from {pct(p.target[0], 0)} to {pct(never['equities_now'], 0)} of the"
        f" portfolio. It earned {pct(never['annual_return'], 1)} a year, but it was a different portfolio by the end,"
        f" with a worst fall of {pct(never['max_drawdown'])}.</p>"
        + "<h3>How wide the ranges should be</h3><p>A range should be wide enough that a trade pays for itself. It"
        " gets wider when trading costs more or when a class moves with the rest of the portfolio, and narrower when"
        f" the class is volatile. For a risk aversion of 4 and this project's trading cost of {pct(COST, 2)}, the"
        " ranges come out as below, in points either side of the target.</p>"
        + table(
            [
                "Asset class",
                "Volatility",
                "Correlation with the rest",
                "Range that pays for itself",
                "The trust's range",
            ],
            wide,
        )
    )


def record(r: Results, a: Answers) -> str:
    """Who did best, year by year, and every measure."""
    t, b = r.table, r.table.loc["benchmark"]
    names = {k: label(x) for k, x in r.approaches.items()}
    rules = [k for k in followable(r) if r.approaches[k].kind != "Policy"]
    top_rule, top_all = (
        t.loc[rules, "annual_return"].astype(float).idxmax(),
        t.drop(index="benchmark")["annual_return"].astype(float).idxmax(),
    )
    ahead = [k for k in rules if t.loc[k, "annual_return"] > b["annual_return"]]
    better = [k for k in rules if t.loc[k, "sharpe"] > b["sharpe"]]
    sharpe = t.drop(index="benchmark")["sharpe"].astype(float).idxmax()
    lead = t.loc["leader", "annual_return"] - b["annual_return"]
    out = [
        f"<p>Of the {len(rules)} rules that change their weights and could have been followed at the time,"
        f" {count(len(ahead))} beat the policy benchmark's {pct(b['annual_return'])} a year after costs, and"
        f" {count(len(better))} had a better Sharpe ratio. The highest return among them was"
        f" {pct(t.loc[top_rule, 'annual_return'])}, from {the(names[top_rule])}. The best Sharpe ratio of all"
        f" {len(names)} was {number(t.loc[sharpe, 'sharpe'])}, from {the(names[sharpe])}.</p>"
    ]
    if r.approaches[top_all].kind == "Long-term":
        out.append(
            f"<p>The highest return of all, {pct(t.loc[top_all, 'annual_return'])} a year, belongs to"
            f" {the(names[top_all])}. That is today's mix held since {month(r.monthly.index[0])}. Nobody in"
            f" {r.monthly.index[0].year} had these assumptions, so read it as what so much in equities would have"
            " earned, not as a tested rule.</p>"
        )
    out.append(
        f"<p>Following the winner {'did not pay' if lead < 0 else 'paid'}. The Leader moves every month to the rule"
        " with the best Sharpe ratio over the last three years, the simplest way to always hold the best performer."
        f" It returned {pct(t.loc['leader', 'annual_return'])} a year, {gap_words(lead)} the benchmark. Today it holds"
        f" {names[r.leader.today]}.</p>"
    )
    lines = ["benchmark", "long_return", "trend", "leader"]
    months = r.monthly.index
    series = [
        {
            "name": "Policy benchmark" if k == "benchmark" else names[k],
            "y": [1.0, *np.cumprod(1.0 + r.monthly[k])],
            "slot": i + 1,
        }
        for i, k in enumerate(lines)
    ]
    labels = [str(months[0] - 1), *(str(m) for m in months)]
    out.append(
        charts.line_chart(
            "growth",
            "Growth of $1",
            "After costs, month by month.",
            list(range(len(labels))),
            labels,
            series,
            lambda x: f"${x:,.0f}" if abs(x - round(x)) < 1e-9 else f"${x:,.2f}",
            "Month end",
            tick_labels=_years(pd.PeriodIndex([months[0] - 1, *months], freq="M")),
            end_labels=False,
        )
    )
    y = a.years
    columns = ["Year", *(names.get(k, "Policy benchmark") for k in y.columns)]
    first, last = y.index[0], y.index[-1]
    part = r.monthly.index[0].month > 1
    ends = {
        first: f" (from {month(r.monthly.index[0]).split()[0]})" if part else "",
        last: f" (to {r.dates[-1]:%B} {r.dates[-1].day})",
    }
    rows = [
        [f"{year}{ends.get(year, '')}", *((pct(x), shade(x, 0.25)) for x in row)]
        for year, row in zip(y.index, y.to_numpy(dtype=float))
    ]
    if r.dates[-1] > LAUNCH:
        rows.append([
            f"Since the rules were fixed, {day(LAUNCH)}",
            *((pct(a.launch[k], 2, True), shade(a.launch[k], 0.10)) for k in y.columns),
        ])
    out.append("<h3>Year by year</h3>" + table(columns, rows, dense=True))
    if r.dates[-1] <= LAUNCH:
        out.append(
            f'<p class="note">The rules were fixed on {day(LAUNCH)}. From the next close on, a last line shows what'
            " happened after that, which no choice made here could have used.</p>"
        )
    w, months_ = a.ways, len(r.monthly)
    out.append(
        "<h3>One record, many ways to state it</h3>"
        + table(
            ["Strategy 1", ""],
            [
                [f"Holding period return over {months_} months", pct(w["holding_period"])],
                ["A year, compounded (the geometric mean)", pct(w["annualized"], 2)],
                ["A year, continuously compounded", pct(w["continuous"], 2)],
                ["A year, simple average (12 x the arithmetic mean)", pct(w["arithmetic_year"], 2)],
                ["A year, after inflation", pct(w["real"], 2)],
                ["Average month, arithmetic", pct(w["arithmetic_month"], 2)],
                ["Average month, geometric", pct(w["geometric_month"], 2)],
            ],
        )
        + "<p>The simple average is always higher, by about half the variance. World equities returned"
        f" {pct(w['world_price'] + w['world_income'])} over the last twelve months: {pct(w['world_price'])} from"
        f" price and {pct(w['world_income'])} from dividends.</p>"
    )
    order = ["benchmark", *r.approaches]
    all_rows = [[MEASURES[m][0], *(FORMATS[MEASURES[m][1]](t.loc[k, m]) for k in order)] for m in MEASURES]
    out.append(
        "<h3>Every measure</h3>"
        + table(
            [
                f"Since {month(r.monthly.index[0])}, after costs",
                *("Policy benchmark" if k == "benchmark" else names[k] for k in order),
            ],
            all_rows,
            tall=True,
            dense=True,
        )
    )
    out.append(
        f'<p class="note">{len(r.monthly)} months. Risk-free rate: 3-month Treasury bills. Benchmark: Strategy 1\'s'
        f" targets, reset at every month end with no cost. Inflation averaged {pct(r.inflation)} a year. The"
        f" safety-first ratio uses the {pct(r.data.required, 2)} the board expects as the lowest acceptable return.</p>"
    )
    return "".join(out)


def attribution(r: Results, a: Answers) -> str:
    """Where each active return came from, and what drives each rule."""
    s, names = a.sources, {k: label(x) for k, x in r.approaches.items()}
    keys = [k for k in s.index if k not in ("cerbt1",)]
    columns = ["Approach", *CLASSES, "All allocation", "Inside the classes", "Costs", "Active return"]
    cells = lambda x: [
        (points(x[c], 1, True), shade(x[c], 0.6)) for c in (*CLASSES, "allocation", "selection", "cost", "active")
    ]  # noqa: E731
    x = a.exposures
    betas = [
        [
            names[k],
            *(number(row[f], 2) for f in row.index[:6]),
            pct(row["alpha"], 1, True),
            number(row["alpha_t"], 1),
            pct(row["r2"], 0),
            pct(row["active_factor_share"], 0),
        ]
        for k, row in x.iterrows()
    ]
    own, lead, m, f = a.style["cerbt1"], a.style["leader"], a.brinson, a.by_factor
    two = [
        [
            c,
            pct(m["weights"][i], 0),
            pct(m["benchmark"][i], 0),
            pct(m["returns"][i]),
            points(m["bhb"][i], 1, True),
            points(m["bf"][i], 1, True),
        ]
        for i, c in enumerate(CLASSES)
    ]
    two.append([
        "Total",
        "",
        "",
        pct(float(m["benchmark"] @ m["returns"])),
        points(m["bhb"].sum(), 1, True),
        points(m["bf"].sum(), 1, True),
    ])
    by_month = [[names[k], *((points(v, 1, True), shade(v, 0.04)) for v in row)] for k, row in f.iterrows()]
    return (
        "<p>Each active return, over the whole record, split by the Brinson-Fachler model: how much came from holding"
        " more or less of each class than the policy, how much from what was held inside the classes, and how much went"
        " on trading. The effects are worked out every day and linked with Cari&ntilde;o's method, so each line adds"
        " up. Figures are points of total return.</p>"
        + table(columns, [[names[k], *cells(s.loc[k])] for k in keys])
        + "<p>Why this model: the other one, by Brinson, Hood and Beebower, credits a class for having gone up."
        f" Brinson-Fachler credits it only for having beaten the benchmark. The Leader in {m['year']}, from its"
        " average weights, shows the difference. The totals agree.</p>"
        + table(
            [
                "Asset class",
                "The Leader held",
                "Policy",
                "The class returned",
                "Allocation, Brinson-Hood-Beebower",
                "Allocation, Brinson-Fachler",
            ],
            two,
        )
        + "<h3>What drives each rule</h3><p>A regression of each rule's monthly returns on six factors built from the"
        " funds. The betas show what it behaved like, and alpha is what the factors do not explain. The last column"
        " is the share of the risk against the benchmark that comes from the factors.</p>"
        + table(["Rule", *x.columns[:6], "Alpha a year", "t", "Explained", "Active risk from factors"], betas)
        + '<p class="note">Interest rates: long Treasuries less bills. Credit: high yield less mortgage bonds.'
        " Inflation: TIPS less long Treasuries. Real estate: REITs less equities. t-statistics use Newey-West"
        " errors.</p>"
        + f"<p>{month(r.monthly.index[-1])} through the same factors, in points: what an average month gives, what each"
        " factor's surprise added, and what was specific to the rule.</p>"
        + table(["Rule", "Expected", *f.columns[1:7], "Specific", "Return"], by_month, dense=True)
        + "<p>Sharpe's style analysis reads a mix from returns alone. For Strategy 1 it finds"
        f" {mix(own['style'], CLASSES)}, and the real targets are {mix(r.data.policies[1].target, CLASSES)}. For the"
        f" Leader, which switches, it can only find an average: {mix(lead['style'], CLASSES)}, against"
        f" {mix(lead['held'], CLASSES)} really held on average.</p>"
    )


def luck(r: Results, a: Answers) -> str:
    """Tests against chance, and how much the settings matter."""
    s, names = a.skill, {k: label(x) for k, x in r.approaches.items()}
    rows = [
        [
            names[k],
            number(x["active_t"], 1),
            number(x["sharpe_gap"], 2, True),
            f"{number(x['low'], 2, True)} to {number(x['high'], 2, True)}",
            number(x["p"], 2),
            pct(x["deflated"], 0),
        ]
        for k, x in s.iterrows()
    ]
    sure = [names[k] for k, x in s.iterrows() if x["p"] < 0.05 and x["sharpe_gap"] > 0]
    best = s["deflated"].astype(float).idxmax()
    said = (
        f"{listed(sure)} {'passes' if len(sure) == 1 else 'pass'} the bootstrap test against the benchmark"
        if sure
        else "None beats the benchmark's Sharpe ratio by more than chance"
    )
    extra = (
        f". Against the same sector funds with no tilt, though, its p-value is {number(a.sector_test['p'])}"
        if "Sector tilts" in sure
        else ""
    )
    t = a.settings
    change = [[names[k], *(pct(v) for v in row)] for k, row in t.iterrows()]
    spread = (t.max(axis=1) - t.min(axis=1)).astype(float)
    widest = spread.idxmax()
    costs = {k: break_even_cost(r, k) for k in ("adaptive_return", "sectors")}
    can = [f"{names[k]} at {pct(v, 2)}" for k, v in costs.items() if finite(v) and v > COST]
    lead = (
        f" Trading costs would take away the lead over the benchmark of {listed(can)} of the value traded."
        if can
        else ""
    )
    return (
        f"<p>With {len(s)} approaches tried on one stretch of history, one of them will look good by luck."
        f" {said}{extra}. The deflated Sharpe ratio is the chance that a Sharpe ratio is above what the luckiest of so"
        f" many skill-free tries would show. The highest is {pct(s.loc[best, 'deflated'], 0)}, from {the(names[best])}."
        " The usual bar is 95%.</p>"
        + table(
            [
                "Approach",
                "t-statistic of active return",
                "Sharpe ratio less the benchmark's",
                "95% interval",
                "p-value",
                "Deflated Sharpe ratio",
            ],
            rows,
        )
        + _combined(r, a)
        + "<h3>How much the settings matter</h3><p>Return a year with one of this project's settings changed, over the"
        f" same {len(r.monthly.loc[a.settings.attrs['start']:])} months for all of them. The most sensitive is"
        f" {names[widest]}: from {pct(t.loc[widest].min())} to {pct(t.loc[widest].max())}.{lead}</p>"
        + table(
            [
                "Approach",
                "As reported",
                "Window: 2 years",
                "4 years",
                "5 years",
                "No trading cost",
                "Cost of 0.30%",
                "Sector limit: 3 points",
                "10 points",
            ],
            change,
        )
        + f'<p class="note">As reported: a window of three years, a cost of {pct(COST, 2)} of the value traded, and'
        f" {LIMIT * 100:.0f} points for sectors.</p>"
    )


def _combined(r: Results, a: Answers) -> str:
    """What the best information ratio could add, if it lasted."""
    w, name = a.with_active, label(r.approaches[a.with_active["key"]])
    if w["information_ratio"] <= 0:
        return "<p>No rule has a positive information ratio, so none would raise the benchmark's Sharpe ratio.</p>"
    times = w["active_risk"] / w["tracking_error"]
    return (
        f"<p>{name} has the best information ratio of the rules, {number(w['information_ratio'])}. If that lasted,"
        " adding its active bets in the right amount could lift the benchmark's Sharpe ratio from"
        f" {number(w['benchmark'])} to {number(w['combined'])}. The right amount is a tracking error of"
        f" {pct(w['active_risk'])}, {number(times, 0)} times what it runs now, so in practice only a small part of that"
        " is within reach.</p>"
    )


def risk(r: Results, a: Answers) -> str:
    """The risk budget, correlations, value at risk and past sell-offs."""
    b, v, s, names = a.budget, a.var, a.stress, {k: label(x) for k, x in r.approaches.items()}
    when, dollars = a.size
    chart = charts.bar_chart(
        "risk-budget",
        "Who carries the risk in Strategy 1",
        "Share of the money and share of the volatility, on the last three years of prices.",
        list(b.index),
        [
            {"name": "Share of the money", "y": list(b["weight"].astype(float)), "slot": 1},
            {"name": "Share of the risk", "y": list(b["share"].astype(float)), "slot": 2},
        ],
        lambda x: pct(x, 0),
        "Asset class",
    )
    rows = [
        [
            c,
            pct(x["weight"], 0),
            pct(x["mctr"]),
            pct(x["actr"], 2),
            pct(x["share"], 0),
            pct(x["component_var"]),
            number(x["reward"]),
            number(x["beta"]),
            pct(x["capm"]),
            pct(x["expected"]),
            points(x["expected"] - x["capm"], 1, True),
        ]
        for c, x in b.iterrows()
    ]
    cells = [
        [c, *((number(v), "" if i == j else shade(v, 1.6)) for j, v in enumerate(row))]
        for i, (c, row) in enumerate(zip(a.correlations.index, a.correlations.to_numpy()))
    ]
    policy, tilt = a.offers["cerbt1"], a.tilt_var
    low, high = b["reward"].astype(float).idxmin(), b["reward"].astype(float).idxmax()
    days = [
        [f"{pct(c, 0)}, one day", *(pct(x[m], 2) for m in v.columns), f"${x['historical'] * dollars / 1e6:,.0f}m"]
        for c, x in v.iterrows()
    ]
    k = a.var_check
    tail = (
        " At 99% the historical figure is larger than the parametric one, because real returns have fatter tails than a"
        " normal distribution."
        if v.loc[0.99, "historical"] > v.loc[0.99, "parametric"]
        else ""
    )
    tests = [c for c in s.columns if c not in ("start", "end", "loss")]
    fall_rows = [
        [f"{day(x['start'])} to {day(x['end'])}", *((pct(x[c]), shade(x[c], 0.5)) for c in ("loss", *tests))]
        for _, x in s.iterrows()
    ]
    return (
        f"<p>Equities are {pct(b.loc['Equities', 'weight'], 0)} of the money and {pct(b.loc['Equities', 'share'], 0)}"
        " of the risk. A mix is balanced when every class offers the same expected return over bills for each unit of"
        f" risk it adds. Here {lower(low)} offer the least ({number(b.loc[low, 'reward'])}) and {lower(high)} the most"
        f" ({number(b.loc[high, 'reward'])}), so moving money from the first to the second would raise the Sharpe"
        " ratio.</p>"
        + chart
        + table(
            [
                "Asset class",
                "Weight",
                "Marginal contribution",
                "Contribution to volatility",
                "Share of risk",
                "Component value at risk, 95%, a year",
                "Excess return per unit of marginal risk",
                "Beta to Strategy 1",
                "Return the CAPM asks for",
                "Return expected",
                "Difference, points",
            ],
            rows,
            dense=True,
        )
        + '<p class="note">Contributions and betas are from the last three years of prices, and returns are average'
        " annual returns on the board's assumptions. In the CAPM columns Strategy 1 stands in for the market.</p>"
        + f"<h3>Correlations</h3><p>Diversification leaves Strategy 1 with {pct(policy.diversification, 0)} of the"
        f" average volatility of its parts, and its weights are as spread out as {number(policy.effective, 1)} equal"
        " positions. The last three years are above the diagonal, the board's long-run assumptions below it.</p>"
        + table(["", *a.correlations.columns], cells)
        + "<h3>Value at risk</h3>"
        + table(
            [
                "Confidence",
                "Parametric",
                "Historical",
                "Monte Carlo",
                "Expected shortfall, parametric",
                "Expected shortfall, historical",
                f"Historical, on {billions(dollars)}",
            ],
            days,
        )
        + "<p>The check: with each month's figure set at the month end before, Strategy 1 lost more than its 95% value"
        f" at risk on {k['over']} of {k['days']:,} days, or {pct(k['share'])}. A perfect model would show"
        f" {pct(k['expected'])}.{tail}</p>"
        + f"<p>Over a month, Strategy 1's 95% value at risk is {pct(tilt['before'], 2)}. Today's tactical tilts would"
        f" change it by {points(tilt['incremental'], 2, True)} points (incremental value at risk), and in a bad month"
        f" they could fall {points_word(tilt['relative'], 2)} behind the policy (relative value at risk).</p>"
        + f"<h3>Past sell-offs</h3><p>What today's weights would have lost in the {count(len(s))} deepest falls of"
        f" world equities since {r.data.market.dates[0]:%B %Y}, bought at the high and left alone until the low.</p>"
        + table(["From the high to the low", "World equities", *(names[c] for c in tests)], fall_rows)
    )


def goals(r: Results, a: Answers) -> str:
    """Mixes for a goal, by horizon and certainty."""
    names = {**{k: label(x) for k, x in r.approaches.items()}, "bills": "Treasury bills only"}
    g = a.goals
    rows = [
        [
            f"{pct(p, 0)} sure",
            *(
                (f"{pct(g['return'].loc[p, y])}: {names[g['best'].loc[p, y]]}", shade(g["return"].loc[p, y], 0.08))
                for y in g["return"].columns
            ),
        ]
        for p in g["return"].index
    ]
    bills, assumed = a.bills["effective"], r.data.board.compound[LONG][N]
    more = bills > assumed
    near = (
        f'<p class="note">Treasury bills yield {pct(bills)} today, {"more" if more else "less"} than the {pct(assumed)}'
        f' the board assumes for the long run. For a goal one year away they offer {"more" if more else "less"} than'
        " the table shows.</p>"
    )
    w = [[names[k], *(money(x) for x in frame.iloc[-1])] for k, frame in a.wealth.items()]
    s = [
        [
            names[k],
            pct(x["lump_sum"]),
            pct(x["time_weighted"]),
            pct(x["monthly"]),
            pct(x["average_cost"], 0),
            money(x["worth"]),
        ]
        for k, x in a.savers.iterrows()
    ]
    return (
        "<p>A goals-based investor asks for a return that is likely enough, over the time the goal is away. For each"
        " horizon and level of certainty, the table shows the mix with the highest floor: the return a year it should"
        " beat that often, on the board's assumptions. Short horizons and high certainty call for low risk. Long"
        " horizons can carry more.</p>"
        + table(
            ["", *(f"{y} year{'s' if y > 1 else ''}" for y in g["return"].columns)],
            rows,
            text_columns=tuple(range(1, 6)),
        )
        + near
        + "<h3>Doubling your money</h3><p>The return a year it takes, and the chance of getting it from each mix.</p>"
        + table(
            ["In", "Return needed a year", *(names[k] for k in a.doubling.columns[1:])],
            [
                [f"{y} years", *(pct(v, 1 if i == 0 else 0) for i, v in enumerate(row))]
                for y, row in a.doubling.iterrows()
            ],
        )
        + f"<h3>What $1 may be worth in {LONG} years</h3><p>From 5,000 simulated paths, each put together from 12-month"
        f" stretches of real returns since {r.data.market.dates[0]:%Y}. The returns are rescaled to the board's"
        " assumptions, so the sell-offs keep their shape.</p>"
        + table(
            [
                "Today's weights",
                "One in 20 worse than",
                "One in 4 worse than",
                "Middle",
                "One in 4 better than",
                "One in 20 better than",
            ],
            w,
        )
        + f"<h3>All at once or month by month</h3><p>Since {month(r.monthly.index[0])}. The time-weighted return"
        " ignores when the money came in, so a lump sum and a monthly saver get the same figure for the same"
        " portfolio. The money-weighted return is what the saver earned, with more weight on the later years. The"
        " saver's average cost is the harmonic mean of the prices paid.</p>"
        + table(
            [
                "Approach",
                "Lump sum, return a year",
                "Saver, time-weighted",
                "Saver, money-weighted",
                "Saver's average cost, share of today's price",
                "Worth of each $1 saved",
            ],
            s,
        )
    )


def checks(r: Results, a: Answers) -> str:
    """The index funds and the math against CalPERS' published figures."""
    f, s = a.funds, a.study
    rows = []
    for what in f["what"].unique():
        x = f[f["what"] == what].set_index("years")
        rows.append([
            what,
            f"{x['as_of'].iloc[0]:%b} {x['as_of'].iloc[0].day}, {x['as_of'].iloc[0].year}",
            *(
                f"{points(x.loc[y, 'funds'])} / {points(x.loc[y, 'published'])}" if y in x.index else ""
                for y in (1, 3, 5, 10)
            ),
        ])
    one = f[f["what"] == "Strategy 1"].set_index("years").sort_index().iloc[-1]
    vol = (s["volatility"] - s["published_volatility"]).abs().max()
    ret = s["published_return"] - s["return"]
    study = [
        [k, pct(x["volatility"]), pct(x["published_volatility"]), pct(x["return"]), pct(x["published_return"])]
        for k, x in s.iterrows()
    ]
    return (
        f"<p><strong>Do the index funds stand in for the trust's benchmarks?</strong> Over {count(one.name)} years,"
        f" Strategy 1's targets held in the funds returned {pct(one['funds'], 2)} a year, against"
        f" {pct(one['published'], 2)} for CalPERS' published benchmark. The largest gap over any period for the three"
        f" strategies is {points_word(f[f['what'].str.startswith('Strategy')]['gap'].abs().max(), 2)} a year. Each cell"
        " shows the funds first and the published benchmark second, in percent a year.</p>"
        + table(["", "To", "1 year", "3 years", "5 years", "10 years"], rows)
        + f"<p><strong>Does the math match CalPERS' own study?</strong> The {len(s)} candidate mixes of the 2026 study,"
        f" rebuilt from its published assumptions, come within {points_word(vol, 2)} of the volatility CalPERS shows"
        f" for each. The net returns come out {points(ret.min(), 2)} to {points(ret.max(), 2)} points a year lower"
        " than CalPERS', and the study does not say enough about its method to explain why.</p>"
        + table(["Mix in the study", "Volatility, rebuilt", "Published", "Net return, rebuilt", "Published"], study)
    )


def method(r: Results, side: dict) -> str:
    """Sources, rules and what is left out."""
    p = r.data.policies[1]
    return f"""<ul>
<li><strong>Prices.</strong> Yahoo Finance: daily closes with dividends for {len(ALL)} index funds from June 2008 to
{day(side['prices'])}. Equities are VT. Bonds are TLT, MBB, LQD, HYG and EMB in the weights of the trust's bond
benchmark. TIPS are TIP, REITs are RWO, commodities are GSG and cash is BIL. The sectors are iShares' ten global
sector funds.</li>
<li><strong>Policy.</strong> CalPERS: the trust's investment policy, the 2022 and 2026 asset allocation studies, the
fact sheets of November 2026 and the review of June 2026. Every figure is in data/calpers with its document and
page.</li>
<li><strong>Rates and inflation.</strong> FRED: 3-month Treasury bills, consumer prices, 10-year breakeven inflation
and potential GDP. <strong>Sector weights.</strong> The month-end holdings of the iShares MSCI ACWI fund, added up
by sector.</li>
<li><strong>No look-ahead.</strong> Each decision uses closes up to that day and trades at the next day's close. The
tests change later prices and check that no earlier decision moves.</li>
<li><strong>Costs.</strong> {pct(COST, 2)} of the value traded, on every trade. The funds' own fees are in their
prices. Taxes, currency hedging and the gap between bid and ask in a crisis are left out.</li>
<li><strong>Limits.</strong> The tilts stay inside the trust's limits:
{listed([f"{lower(c)} {pct(lo, 0)} to {pct(hi, 0)}" for c, lo, hi in zip(CLASSES, p.low, p.high)])}. The long-term
and adaptive mixes use the limits CalPERS' staff set to look for candidate mixes in the 2026 study:
{listed([f"{lower(c)} {pct(lo, 0)} to {pct(hi, 0)}" for c, lo, hi in zip(RISKY, *r.data.limits)])}.</li>
<li><strong>Left out.</strong> Private assets, active funds, leverage, short positions and derivatives. The trust's
strategies hold no private assets, and their targets add up to 100%, with no borrowing. The liabilities behind the
trust are left out too, because each employer has its own.</li>
<li>Past returns say little about future ones, and the board's assumptions are estimates. CFA Institute does not
endorse this project. The formula guide, docs/formulas.md, lists every formula by curriculum topic.</li></ul>"""
