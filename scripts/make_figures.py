"""Writes the README figures in docs/ as standalone SVG files.

Runs the project on the downloads in data/cache, or with --sample on the
offline sample, and turns five charts into SVG files with their title,
legend and note, in the report's light colors.

    python scripts/make_figures.py            # after `allocation download`
    python scripts/make_figures.py --sample
"""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path

import pandas as pd

from asset_allocation import analysis, charts, load, pipeline, report
from asset_allocation.policy import CLASSES
from asset_allocation.text import day, label, month

FIGURES = {"frontier-20": "frontier.svg", "growth": "growth.svg", "drift": "rebalancing.svg"}
SHOWN = (
    "cerbt1",
    "sixty_forty",
    "long_return",
    "long_risk",
    "long_sharpe",
    "adaptive_return",
    "adaptive_sharpe",
    "adaptive_risk",
    "tilts",
    "trend",
    "ladder",
    "insurance",
    "leader",
)
COLORS = {
    "--surface": "#ffffff",
    "--ink": "#191919",
    "--ink-2": "#666666",
    "--ink-3": "#8a8a8a",
    "--grid": "#e7e7e7",
    "--axis": "#c2c2c2",
    "--s1": "#257de0",
    "--s2": "#f47230",
    "--s3": "#00b894",
    "--s4": "#f2a600",
    "--s5": "#ee7fac",
    "--s6": "#008a17",
}
STYLE = """
.grid { stroke: #e7e7e7; stroke-width: 1; }
.axis { stroke: #c2c2c2; stroke-width: 1; }
.area { stroke: #ffffff; stroke-width: 1; }
.tick, .axislabel { fill: #666666; font-size: 12px; }
.ref { stroke: #666666; stroke-width: 1.5; stroke-dasharray: 6 4; }
.reflabel, .endlabel { fill: #191919; font-size: 12px; }
.barlabel { fill: #666666; font-size: 11px; }
.rowlabel, .dotlabel { fill: #191919; font-size: 12.5px; }
.dotlabel { paint-order: stroke; stroke: #ffffff; stroke-width: 4px; stroke-linejoin: round; }
.line { fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.dot { stroke-width: 2; }
.dot.ring { stroke: #ffffff; }
.title { font-size: 15px; font-weight: 600; fill: #191919; }
.subtitle, .legendtext, .note { font-size: 12.5px; fill: #666666; }
"""


def colors(text: str) -> str:
    for var, hex_ in COLORS.items():
        text = text.replace(f"var({var})", hex_)
    return text


def lines(text: str, width: int, y: float, cls: str, step: float = 16) -> tuple[str, float]:
    parts = textwrap.wrap(re.sub(r"<[^>]+>", "", text), width)
    return (
        "".join(f'<text class="{cls}" x="0" y="{y + i * step:.0f}">{part}</text>' for i, part in enumerate(parts)),
        y + len(parts) * step,
    )


def standalone(figure: str) -> str:
    """One report chart as an SVG file that carries its own title and legend."""
    title = re.search(r'<span class="title">(.*?)</span>', figure, re.S).group(1)
    subtitle = re.search(r'<span class="subtitle">(.*?)</span>', figure, re.S).group(1)
    note = re.search(r'<p class="note">(.*?)</p>', figure, re.S)
    keys = re.findall(r'<span class="key">(<svg[^>]*>.*?</svg>)(.*?)</span>', figure, re.S)
    plot = re.search(r'<div class="plot"><svg viewBox="0 0 (\d+) (\d+)"[^>]*>(.*?)</svg>', figure, re.S)
    w, h, inner = int(plot.group(1)), int(plot.group(2)), plot.group(3)
    inner = re.sub(
        r'<(?:line|rect|circle) class="(?:cross|band|halo|here)"[^>]*/>', "", inner
    )  # only the hover script uses these
    head, y = lines(title, 100, 18, "title", 19)
    more, y = lines(subtitle, 122, y + 2, "subtitle")
    head += more
    if keys:
        x, y = 0.0, y + 8
        for key, name in keys:
            attributes, body = re.search(r"<svg([^>]*)>(.*)</svg>", key, re.S).groups()
            wide = float(re.search(r'width="(\d+)"', attributes).group(1))
            head += (
                f'<g transform="translate({x:.0f},{y - 10:.0f})">{body}</g><text class="legendtext"'
                f' x="{x + wide + 6:.0f}" y="{y:.0f}">{name}</text>'
            )
            x += wide + 24 + 7.0 * len(re.sub(r"&[^;]+;", "x", name))
        y += 8
    top = y + 4
    foot, end = lines(note.group(1), 122, top + h + 14, "note") if note else ("", top + h)
    height = end + 6
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -4 {w + 16} {height + 8:.0f}" width="{w + 16}"'
        f' height="{height + 8:.0f}" font-family="system-ui, -apple-system, Segoe UI,'
        f' sans-serif"><style>{STYLE}</style><rect x="-8" y="-4" width="{w + 16}" height="{height + 8:.0f}"'
        f' fill="#ffffff"/>{colors(head)}<g transform="translate(0,{top:.0f})">{colors(inner)}</g>{foot}</svg>\n'
    )


def allocations(results: pipeline.Results) -> str:
    rows = [(label(results.approaches[k]), results.approaches[k].today) for k in SHOWN]
    return charts.mix_chart(
        "today",
        f"The weights each approach asks for on {day(results.dates[-1])}",
        "Percent of the portfolio.",
        rows,
        list(CLASSES),
        "Approach",
    )


def weights(results: pipeline.Results, key: str) -> str:
    held = analysis.class_history(results, key)
    ticks = [str(m.year) if m.month == 12 and m.year % 2 == 0 else "" for m in held.index]
    return charts.area_chart(
        "weights",
        f"What {label(results.approaches[key])} held",
        f"Weights at each month end since {month(held.index[0])}.",
        [str(m) for m in held.index],
        list(CLASSES),
        held.to_numpy(),
        lambda v: f"{v * 100:.0f}%",
        "Month end",
        tick_labels=ticks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("docs"))
    args = parser.parse_args()
    data, side = load.dataset(Path("data"), None if args.sample else Path("data/cache"))
    results = pipeline.run(data)
    html = report.render(results, side, analysis.answer(results, side, Path("data")))
    figures = {
        m.group(1): m.group(0) for m in re.finditer(r'<figure class="chart" id="([^"]+)".*?</figure>', html, re.S)
    }
    chosen = {name: figures[key] for key, name in FIGURES.items()}
    chosen["allocations.svg"], chosen["weights.svg"] = allocations(results), weights(results, "adaptive_sharpe")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, figure in chosen.items():
        (args.out / name).write_text(standalone(figure), encoding="utf-8")
        print(args.out / name)
    print(f"on prices to {pd.Timestamp(side['prices']):%B %d, %Y}")


if __name__ == "__main__":
    main()
