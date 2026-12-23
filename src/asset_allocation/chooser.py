"""The interactive part of the report: rank and filter the approaches, look
inside one, and pick a mix by its level of risk.

Python works out every number and writes the page with all approaches in it,
so it reads without a script. The script sorts, filters, draws the charts
of the approach picked, and simulates the chance of reaching a goal.
"""

from __future__ import annotations

import json

import numpy as np

from . import charts
from .analysis import class_history, frontier, limit_sets, prospect
from .dynamic import FLOOR, MULTIPLE
from .market import ALL, expand
from .measures import MEASURES
from .pipeline import KINDS, Results
from .policy import CLASSES
from .sectors import LIMIT
from .text import FORMATS, FUND_NAMES, KIND_NAMES, day, esc, label, mix, month, pct

# Figures for today's weights on the board's assumptions.
EXPECTED = {
    "compound": ("Expected return a year", "pct", True),
    "sigma": ("Expected volatility", "pct", False),
    "e_sharpe": ("Expected Sharpe ratio", "num", True),
    "var": ("Loss in a bad year, one in 20", "pct", False),
    "loss_chance": ("Chance of a losing year", "pct0", False),
    "diversification": ("Diversification ratio", "num", False),
    "effective": ("Effective number of asset classes", "num", True),
}
LIMIT_NAMES = {"trust": "The trust's own limits", "study": "The limits of the 2026 study", "none": "No limits"}
DEFAULT = "sharpe"


def describe(results: Results) -> dict[str, str]:
    """What each approach does, in a sentence or two."""
    p = results.data.policies
    study = "within the limits of the 2026 study"
    goals = {
        "return": "The highest expected return",
        "risk": "The lowest volatility",
        "sharpe": "The highest expected return over bills per unit of volatility",
        "sortino": "The highest expected return over bills per unit of downside deviation",
        "treynor": "The highest expected return over bills per unit of beta to the policy",
        "cvar": "The smallest average loss in the worst 5% of months",
        "parity": (
            "Each of the five risky classes carries the same share of the risk. It uses no expected returns and no"
            " limits"
        ),
    }
    out = {
        f"cerbt{n}": f"The trust's own targets: {mix(p[n].target, CLASSES)}. Back to them at every month end."
        for n in p
    }
    out["sixty_forty"] = "World equities and bonds only, the usual yardstick. Back to 60 and 40 at every month end."
    out["equal"] = "A fifth in each of the five risky classes, back to equal at every month end."
    for goal, text in goals.items():
        where = "" if goal == "parity" else f", {study}"
        out[f"long_{goal}"] = (
            f"{text}{where}. Built on the board's 20-year assumptions, brought up to today for what prices have done"
            " since. The record shows today's mix held since the start, so it was picked with today's knowledge."
        )
        out[f"adaptive_{goal}"] = (
            f"{text}{where}. Estimated from the last three years of prices and worked out again at every month end."
        )
    out["tilts"] = (
        "Strategy 1 with small moves toward classes with strong 12-month momentum, inside the trust's own limits. The"
        " Black-Litterman model sets the size of the moves."
    )
    out["trend"] = (
        "Strategy 1, except that a class trading below its average of the last ten months is swapped for Treasury bills"
        " until it recovers."
    )
    out["sectors"] = (
        f"Strategy 1, with the equities held as ten sector funds that move up to {LIMIT * 100:.0f} points from their"
        " market weight toward the sectors with stronger momentum."
    )
    out["ladder"] = (
        "Moves between the trust's Strategies 1, 2 and 3, and then toward bills, to keep expected volatility at the"
        f" {pct(results.data.board_risk, 2)} the board accepted for Strategy 1. It trades when a class is outside the"
        " trust's limits."
    )
    out["insurance"] = (
        f"Holds {MULTIPLE:.0f} dollars of Strategy 1 for each dollar above a floor, and bills with the rest. The floor"
        f" is {FLOOR:.0%} of the highest value so far."
    )
    out["leader"] = (
        "At every month end, moves to the rule with the best Sharpe ratio over the last three years, after costs. The"
        " long-term mixes are left out, because they use today's knowledge."
    )
    return out


def _fine(x, digits: int = 5):
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def payload(results: Results, before: Results) -> dict:
    """Everything the script needs, rounded."""
    texts = describe(results)
    mix_ = results.data.market.mix
    rows = []
    for key, a in results.approaches.items():
        o = prospect(results, a.today)
        value = np.concatenate([[1.0], np.cumprod(1.0 + results.monthly[key].to_numpy())])
        funds, then = expand(a.today, mix_, a.sectors), expand(
            before.approaches[key].today, mix_, before.approaches[key].sectors
        )
        months = class_history(results, key)
        rows.append({
            "key": key,
            "name": label(a),
            "short": a.name,
            "kind": a.kind,
            "text": texts[key],
            "today": [_fine(w) for w in a.today],
            "before": [_fine(w) for w in before.approaches[key].today],
            "funds": [[i, _fine(f), _fine(t)] for i, (f, t) in enumerate(zip(funds, then)) if f > 5e-6 or t > 5e-6],
            "m": {
                **{m: _fine(results.table.loc[key, m]) for m in MEASURES},
                "compound": _fine(o.compound),
                "sigma": _fine(o.sigma),
                "e_sharpe": _fine(o.sharpe),
                "var": _fine(o.var),
                "loss_chance": _fine(o.loss_chance),
                "diversification": _fine(o.diversification),
                "effective": _fine(o.effective),
            },
            "average": _fine(o.average),
            "growth": [_fine(v, 4) for v in value],
            "held": [int(round(w * 1000)) for w in months.to_numpy().ravel()],
        })
    bench = np.concatenate([[1.0], np.cumprod(1.0 + results.monthly["benchmark"].to_numpy())])
    curves = {}
    for horizon in results.data.board.compound:
        curves[str(horizon)] = {}
        for limits in limit_sets(results):
            f = frontier(results, horizon, limits)
            curves[str(horizon)][limits] = [
                [_fine(r.sigma), _fine(r.compound), _fine(r.average), *(_fine(w) for w in r[1:6])]
                for r in f.itertuples()
            ]
    months = class_history(results, "cerbt1").index
    return {
        "classes": list(CLASSES),
        "funds": [[t, FUND_NAMES[t]] for t in ALL],
        "kinds": KIND_NAMES,
        "measures": {k: list(v) for k, v in {**EXPECTED, **MEASURES}.items()},
        "months": [m.strftime("%b %Y") for m in months],
        "record": month(results.monthly.index[0]),
        "today": day(results.dates[-1]),
        "then": day(before.dates[-1]),
        "rows": rows,
        "benchmark": {
            "m": {m: _fine(results.table.loc["benchmark", m]) for m in MEASURES},
            "growth": [_fine(v, 4) for v in bench],
        },
        "cash": {str(h): _fine(v[-1]) for h, v in results.outlook.items()},
        "curves": curves,
    }


COLUMNS = {
    "compound": "Expected return",
    "sigma": "Expected volatility",
    "annual_return": "Return since {year}",
    "max_drawdown": "Largest fall",
}
VOLATILITY, RETURNS, FALLS = (6, 8, 10, 12, 14), (5, 5.5, 6, 6.5), (12, 16, 20, 24)  # the limits offered, in percent


def _options(items) -> str:
    """items are (value, text, picked)."""
    return "".join(
        f'<option value="{v}"{" selected" if picked else ""}>{esc(text)}</option>' for v, text, picked in items
    )


def _limit(name: str, text: str, values) -> str:
    options = _options([("", "Any", False), *((v / 100, f"{v:g}%", False) for v in values)])
    return f'<label>{esc(text)}<select id="{name}">{options}</select></label>'


def _field(name: str, text: str, value, step: str, low: str = "0") -> str:
    box = f'<input id="{name}" type="number" value="{value}" step="{step}" min="{low}" inputmode="decimal">'
    return f"<label>{esc(text)}{box}</label>"


def _row(r: dict, specs: dict, year: int) -> str:
    """One approach in the list: its name, its weights and five figures."""

    def cell(key: str, title: str, kind: str = "n") -> str:
        return f'<span class="{kind}" data-label="{esc(title)}">{esc(FORMATS[specs[key][1]](r["m"][key]))}</span>'

    who = f'<span class="who"><strong>{esc(r["short"])}</strong><small>{esc(KIND_NAMES[r["kind"]])}</small></span>'
    cells = cell(DEFAULT, specs[DEFAULT][0], "n first") + "".join(
        cell(k, t.format(year=year)) for k, t in COLUMNS.items()
    )
    button = (
        '<button type="button" class="pick"'
        f' aria-pressed="false">{who}{charts.stack(r["today"], CLASSES)}{cells}</button>'
    )
    return f'<li data-key="{r["key"]}">{button}</li>'


def section(results: Results, data: dict) -> str:
    """The chooser as it stands before the script runs: every approach, best
    Sharpe ratio first."""
    specs, year = data["measures"], results.monthly.index[0].year
    ahead = [(k, v[0], False) for k, v in EXPECTED.items()]
    ahead += [("goal", "Chance of reaching a goal", False), ("utility", "Utility for a risk aversion", False)]
    past = [(k, v[0], k == DEFAULT) for k, v in MEASURES.items()]
    rank = (
        f'<select id="rank"><optgroup label="Expected from here, for today&#x27;s weights">{_options(ahead)}</optgroup>'
        f'<optgroup label="Since {esc(data["record"])}, after costs">{_options(past)}</optgroup></select>'
    )
    limits = (
        _limit("max_sigma", "Expected volatility at most", VOLATILITY)
        + _limit("min_return", "Expected return at least", RETURNS)
        + _limit("max_fall", "Largest fall at most", FALLS)
    )
    goal = (
        _field("start", "Start with, $", 100000, "1000")
        + _field("add", "Add each year, $ (minus to spend)", 5000, "500", "")
        + _field("target", "Reach, $", 300000, "1000")
        + _field("years", "In years", 15, "1", "1")
    )
    aversion = _field("aversion", "Risk aversion, 1 (bold) to 10 (careful)", 4, "0.5")
    kinds = "".join(
        f'<label class="tick-box"><input type="checkbox" value="{k}" checked>{esc(KIND_NAMES[k])}</label>'
        for k in KINDS
    )
    legend = "".join(
        f'<span class="key"><i style="background:var(--s{i + 1})"></i>{esc(c)}</span>' for i, c in enumerate(CLASSES)
    )
    heads = "".join(f"<span>{esc(t.format(year=year))}</span>" for t in COLUMNS.values())
    rows = "".join(_row(r, specs, year) for r in sorted(data["rows"], key=lambda r: -r["m"][DEFAULT]))
    numbers = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")  # no name can close the script tag
    return f"""<form class="controls" id="controls" onsubmit="return false">
<label class="wide">Rank by{rank}</label>{limits}
<div id="goal_fields" class="extra" hidden>{goal}
<p class="note">Only the strategic mixes are ranked by goal. The other rules change their weights, so today's say
little about what they will hold in a few years.</p></div>
<div id="utility_fields" class="extra" hidden>{aversion}</div>
<fieldset><legend>Kinds of strategy</legend>{kinds}</fieldset></form>
<p id="verdict" class="verdict" aria-live="polite" hidden></p>
<div class="legend classes">{legend}</div>
<div class="heads" aria-hidden="true"><span>Approach</span><span>Weights today, %</span>
<span id="first_head">{esc(specs[DEFAULT][0])}</span>{heads}</div>
<ol class="rows" id="rows">{rows}</ol>
<p><button type="button" id="more" class="quiet" hidden></button></p>
<div id="detail" class="card detail" hidden></div>
<noscript><p class="note">Sorting, filtering and the view of one approach need JavaScript. Every number is also in the
tables below and in the CSV files.</p></noscript>
<script type="application/json" id="chooser-data">{numbers}</script>"""


def explorer(data: dict) -> str:
    """The efficient frontier with a slider, one step for each mix on it."""
    horizons = _options([(h, f"{h} years", h == "20") for h in data["curves"]])
    limits = _options([(k, v, k == "study") for k, v in LIMIT_NAMES.items()])
    steps = len(data["curves"]["20"]["study"]) - 1
    return f"""<form class="controls" onsubmit="return false">
<label>Assumptions for the next<select id="horizon">{horizons}</select></label>
<label>Limits<select id="limits">{limits}</select></label>
<label class="wide">Risk: lowest on the left, highest return on the right
<input id="step" type="range" min="0" max="{steps}" value="24"></label></form>
<div id="picked" class="card picked"></div>"""
