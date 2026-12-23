"""The HTML report, summary.json and the CSV files behind them.

The report is one self-contained file: the charts are inline SVG, and the
styles, the numbers and the scripts are inline too, so nothing loads from
the network.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import chooser, sections
from .analysis import Answers, class_history, followable
from .market import ALL, expand
from .measures import MEASURES
from .pipeline import Results
from .policy import CLASSES, RISKY
from .sectors import SECTORS
from .text import KIND_NAMES, esc, finite, label

WEB = Path(__file__).with_name("web")  # the style sheet and the two scripts


SECTIONS = [
    ("choose", "Choose a portfolio"),
    ("risk-level", "Pick a level of risk"),
    ("strategic", "Strategic allocation"),
    ("tactical", "Tactical allocation"),
    ("dynamic", "Dynamic allocation"),
    ("sector", "Sector allocation"),
    ("rebalancing", "Rebalancing: calendar or range"),
    ("record", "The record"),
    ("attribution", "Where the differences came from"),
    ("luck", "Skill or luck"),
    ("risk", "Risk"),
    ("goals", "Planning for a goal"),
    ("checks", "Checks against CalPERS"),
    ("method", "Data, method and limits"),
]


def web(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


def render(r: Results, side: dict, a: Answers) -> str:
    """The whole page."""
    data = chooser.payload(r, a.before)
    bodies = {
        "choose": lambda: sections.choose(r, a, data),
        "risk-level": lambda: sections.risk_level(r, a, data),
        "strategic": lambda: sections.strategic(r, a, side),
        "tactical": lambda: sections.tactical(r, a),
        "dynamic": lambda: sections.dynamic(r, a),
        "sector": lambda: sections.sectors(r, a),
        "rebalancing": lambda: sections.rebalancing(r, a),
        "record": lambda: sections.record(r, a),
        "attribution": lambda: sections.attribution(r, a),
        "luck": lambda: sections.luck(r, a),
        "risk": lambda: sections.risk(r, a),
        "goals": lambda: sections.goals(r, a),
        "checks": lambda: sections.checks(r, a),
        "method": lambda: sections.method(r, side),
    }
    parts = [sections.top(r, side, a), sections.contents(SECTIONS)]
    for i, (key, title) in enumerate(SECTIONS, 1):
        parts.append(f'<h2 id="{key}">{i}. {esc(title)}</h2>{bodies[key]()}')
    parts.append('<footer>Sanjay Nair, CFA · <a href="https://sswnair.github.io">sswnair.github.io</a></footer>')
    style, scripts = web("style.css"), web("charts.js") + web("chooser.js")
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
        ' initial-scale=1">'
        f"<title>Asset allocation on live prices</title><style>{style}</style></head>"
        f"<body><main>{''.join(parts)}</main><script>{scripts}</script></body></html>"
    )


def summary(r: Results, side: dict, a: Answers) -> dict:
    """The numbers the website shows."""
    t = r.table
    b = t.loc["benchmark"]
    rules = [k for k in followable(r) if r.approaches[k].kind != "Policy"]

    def clean(x):
        return round(float(x), 6) if finite(x) else None

    return {
        "data_as_of": {
            "prices": str(side["prices"].date()),
            "treasury_bills": str(side["bills"].date()),
            "sector_weights": str(side["sectors"].date()),
            "consumer_prices": str(side["consumer_prices"]),
            "calpers_assumptions": str(r.data.board.as_of.date()),
        },
        "late_dividends": [
            {"fund": x.fund, "due": str(x.due.date()), "usual": clean(x.income)} for x in side["late"].itertuples()
        ],
        "record": {"from": str(r.monthly.index[0]), "to": str(r.monthly.index[-1]), "months": len(r.monthly)},
        "benchmark": {m: clean(b[m]) for m in MEASURES},
        "approaches": {
            k: {
                "name": label(x),
                "kind": KIND_NAMES[x.kind],
                "weights": {c: clean(w) for c, w in zip(CLASSES, x.today)},
                "a_month_ago": {c: clean(w) for c, w in zip(CLASSES, a.before.approaches[k].today)},
                "expected_return": clean(a.offers[k].compound),
                "expected_volatility": clean(a.offers[k].sigma),
                **{m: clean(t.loc[k, m]) for m in MEASURES},
            }
            for k, x in r.approaches.items()
        },
        "best": {
            name: getattr(t.drop(index="benchmark")[m].astype(float), how)()
            for name, m, how in (
                ("return", "annual_return", "idxmax"),
                ("risk", "volatility", "idxmin"),
                ("sharpe", "sharpe", "idxmax"),
                ("fall", "max_drawdown", "idxmin"),
            )
        },
        "leader_holds": r.leader.today,
        "month_ago": str(a.before.dates[-1].date()),
        "rules": {
            "tried": len(rules),
            "ahead": sum(bool(t.loc[k, "annual_return"] > b["annual_return"]) for k in rules),
            "better_sharpe": sum(bool(t.loc[k, "sharpe"] > b["sharpe"]) for k in rules),
        },
        "sector_tilt": {"gain": clean(a.sector_test["tilt"]), "t": clean(a.sector_test["t"])},
        "sectors": {s: {"market": clean(m), "tilted": clean(w)} for s, m, w in zip(SECTORS, r.sector[0], r.sector[2])},
        "sector_funds_at_market_weights": clean(a.sector_test["funds"]),
        "strategy_1": {
            "assets_usd": a.size[1],
            "assets_as_of": str(a.size[0].date()),
            "drifted": {c: clean(x) for c, x in a.drift["today"].items()},
            "breaches": [c for c in a.drift.index[a.drift["breach"]]],
        },
        "expected_returns": {c: clean(x) for c, x in a.expected["today_20"].items()},
        "volatility_now": {k: clean(v) for k, v in a.volatility.items()},
    }


def write(r: Results, side: dict, a: Answers, out: Path) -> Path:
    """report.html, summary.json and the CSV files."""
    out.mkdir(parents=True, exist_ok=True)
    names = {k: label(x) for k, x in r.approaches.items()}
    mix_ = r.data.market.mix
    today = pd.DataFrame(
        {k: [*x.today, *expand(x.today, mix_, x.sectors)] for k, x in r.approaches.items()}, index=[*CLASSES, *ALL]
    ).T
    today.insert(0, "kind", [KIND_NAMES[x.kind] for x in r.approaches.values()])
    today.insert(0, "name", list(names.values()))
    history = pd.concat({k: class_history(r, k) for k in r.approaches}, names=["approach", "month"])
    outputs = {
        "allocations": today,
        "measures": r.table,
        "monthly_returns": r.monthly.assign(treasury_bills=r.cash),
        "weights_by_month": history,
        "by_year": a.years,
        "rebalancing": a.rebalancing,
        "expected_returns": a.expected,
        "attribution": a.sources,
        "skill": a.skill,
        "settings": a.settings,
        "factor_exposures": a.exposures,
        "risk_budget": a.budget,
        "value_at_risk": a.var,
        "stress": a.stress,
        "goals_best": a.goals["best"],
        "goals_return": a.goals["return"],
        "by_risk_aversion": a.aversion,
        "drift": a.drift,
        "check_funds": a.funds,
        "check_study": a.study,
        "frontier": pd.concat(
            {
                f"{h} years, {k}": pd.DataFrame(c, columns=["volatility", "compound_return", "average_return", *RISKY])
                for h, sets in chooser.payload(r, a.before)["curves"].items()
                for k, c in sets.items()
            },
            names=["frontier", "point"],
        ),
    }
    for name, frame in outputs.items():
        frame.to_csv(out / f"{name}.csv", float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(summary(r, side, a), indent=2, default=str) + "\n", encoding="utf-8")
    path = out / "report.html"
    path.write_text(render(r, side, a), encoding="utf-8")
    return path
