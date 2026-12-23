"""Inline SVG charts for the report: lines, grouped bars, dot plots, stacked
areas, ranges and scatter plots.

Each chart is an HTML <figure> with the SVG, a legend when there are two or
more series, a hover and keyboard readout, and a table with every value (the
'Show the numbers' panel), so no value depends on hovering. Colors come from
CSS variables defined in report.py, in a fixed order: series 1 is always
--s1, series 2 --s2, and so on, in light and dark mode alike. The six asset
classes keep the same six colors everywhere.

Marks follow one spec: 2px lines, 8px markers with a 2px ring in the surface
color, bars at most 24px wide with a 4px rounded end and a square base,
hairline solid gridlines, and dashed 1.5px reference lines that carry their
name and value.
"""

from __future__ import annotations

import html
import json
import math

import numpy as np

WIDTH = 800
HEIGHT = 310
MARGIN = {"top": 16, "right": 132, "bottom": 40, "left": 56}


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def nice_step(span: float, target: int = 5) -> float:
    raw = span / max(target, 1)
    if raw <= 0 or not math.isfinite(raw):
        return 1.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def nice_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round tick values covering [lo, hi]."""
    if hi == lo:
        hi, lo = hi + 1, lo - 1
    step = nice_step(hi - lo, target)
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5 and len(ticks) < 40:
        ticks.append(round(v, 10))
        v += step
    if ticks[-1] < hi:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


class Scale:
    def __init__(self, d0: float, d1: float, r0: float, r1: float):
        self.d0, self.d1, self.r0, self.r1 = d0, d1, r0, r1

    def __call__(self, v: float) -> float:
        if self.d1 == self.d0:
            return (self.r0 + self.r1) / 2
        return self.r0 + (v - self.d0) * (self.r1 - self.r0) / (self.d1 - self.d0)


def _legend(series) -> str:
    if len(series) < 2:
        return ""
    items = []
    for s in series:
        slot = s.get("slot", 1)
        if s.get("kind") == "bar":
            key = (
                '<svg width="12" height="12" aria-hidden="true"><rect x="0" y="0" width="12" height="12" rx="3"'
                f' fill="var(--s{slot})"/></svg>'
            )
        elif s.get("kind") == "dot":
            fill = "var(--surface)" if s.get("hollow") else f"var(--s{slot})"
            key = (
                f'<svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5" fill="{fill}" '
                f'stroke="var(--s{slot})" stroke-width="2"/></svg>'
            )
        else:
            dash = ' stroke-dasharray="4 3"' if s.get("dashed") else ""
            key = (
                '<svg width="18" height="12" aria-hidden="true"><line x1="1" y1="6" x2="17" y2="6"'
                f' stroke="var(--s{slot})" stroke-width="2.5"{dash} stroke-linecap="round"/></svg>'
            )
        items.append(f'<span class="key">{key}{esc(s["name"])}</span>')
    return f'<div class="legend">{"".join(items)}</div>'


def _table(x_label: str, x_values, series, fmt) -> str:
    head = "".join(f"<th>{esc(s['name'])}</th>" for s in series)
    rows = []
    for i, xv in enumerate(x_values):
        cells = []
        for s in series:
            v = s["y"][i] if i < len(s["y"]) else None
            cells.append(f"<td>{esc(fmt(v)) if v is not None and np.isfinite(v) else ''}</td>")
        rows.append(f"<tr><th scope=\"row\">{esc(xv)}</th>{''.join(cells)}</tr>")
    return (
        '<details class="numbers"><summary>Show the numbers</summary><div class="scroll"><table>'
        f'<thead><tr><th>{esc(x_label)}</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>'
    )


def _figure(chart_id: str, title: str, subtitle: str, svg: str, legend: str, table: str, points, note: str = "") -> str:
    # "<" is written as \u003c so that no name can open or close a tag inside the script block.
    data = json.dumps(points, separators=(",", ":")).replace("<", "\\u003c")
    note_html = f'<p class="note">{note}</p>' if note else ""
    return (
        f'<figure class="chart" id="{chart_id}" tabindex="0" aria-label="{esc(title)}. Use the arrow keys to read'
        f' values."><figcaption><span class="title">{esc(title)}</span><span'
        f' class="subtitle">{esc(subtitle)}</span></figcaption>{legend}<div class="plot">{svg}<div class="tip"'
        f' role="status" aria-live="polite"></div></div>{note_html}{table}<script type="application/json"'
        f' class="chart-data">{data}</script></figure>'
    )


def _axes(xs_px, x_labels, y_ticks, y, fmt_y, width, height, m, rotate=False) -> list[str]:
    out = []
    for t in y_ticks:
        py = y(t)
        out.append(f'<line class="grid" x1="{m["left"]}" x2="{width - m["right"]}" y1="{py:.1f}" y2="{py:.1f}"/>')
        out.append(f'<text class="tick" x="{m["left"] - 8}" y="{py + 4:.1f}" text-anchor="end">{esc(fmt_y(t))}</text>')
    for px, lab in zip(xs_px, x_labels):
        if lab:
            out.append(
                f'<text class="tick" x="{px:.1f}" y="{height - m["bottom"] + 18}"'
                f' text-anchor="middle">{esc(lab)}</text>'
            )
    return out


def line_chart(
    chart_id: str,
    title: str,
    subtitle: str,
    x_values,
    x_labels,
    series,
    fmt_y,
    x_label: str,
    refs=(),
    y_min=None,
    y_max=None,
    x_numeric=None,
    tick_every: int = 1,
    tick_labels=None,
    end_labels: bool = True,
    note: str = "",
    height: int = HEIGHT,
    fmt_table=None,
) -> str:
    """Lines over shared x values. series: dicts with name, y (list), slot,
    and optional dashed, markers ('end' or 'all'). refs: horizontal ('y') or
    vertical ('x') reference lines as dicts with value and label. The axis
    shows every nth of x_labels, or tick_labels when given."""
    m = dict(MARGIN)
    if not end_labels:
        m["right"] = 104 if any(r.get("axis", "y") == "y" for r in refs) else 24
    width = WIDTH
    n = len(x_values)
    xnum = np.asarray(x_numeric if x_numeric is not None else range(n), dtype=float)
    finite = [v for s in series for v in s["y"] if v is not None and np.isfinite(v)]
    finite += [r["value"] for r in refs if r.get("axis", "y") == "y"]
    lo = min(finite) if y_min is None else y_min
    hi = max(finite) if y_max is None else y_max
    ticks = nice_ticks(lo, hi)
    y = Scale(ticks[0], ticks[-1], height - m["bottom"], m["top"])
    x = Scale(xnum.min(), xnum.max(), m["left"] + 8, width - m["right"] - 8)
    xs_px = [x(v) for v in xnum]
    last_shown = (n - 1) % tick_every == 0 or (n - 1) % tick_every >= tick_every / 2
    labels = (
        tick_labels
        if tick_labels is not None
        else [lab if i % tick_every == 0 or (i == n - 1 and last_shown) else "" for i, lab in enumerate(x_labels)]
    )
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(xs_px, labels, ticks, y, fmt_y, width, height, m)
    parts.append(
        f'<line class="axis" x1="{m["left"]}" x2="{width - m["right"]}" y1="{height - m["bottom"]:.1f}"'
        f' y2="{height - m["bottom"]:.1f}"/>'
    )
    for r in refs:
        if r.get("axis", "y") == "y":
            py = y(r["value"])
            parts.append(f'<line class="ref" x1="{m["left"]}" x2="{width - m["right"]}" y1="{py:.1f}" y2="{py:.1f}"/>')
            parts.append(
                f'<text class="reflabel" x="{width - m["right"] + 6}" y="{py + 4:.1f}">{esc(r["label"])}</text>'
            )
        else:
            px = x(r["value"])
            parts.append(
                f'<line class="ref" x1="{px:.1f}" x2="{px:.1f}" y1="{m["top"]}" y2="{height - m["bottom"]:.1f}"/>'
            )
            parts.append(f'<text class="reflabel" x="{px + 6:.1f}" y="{m["top"] + 10}">{esc(r["label"])}</text>')
    end_slots = []
    for s in series:
        slot = s.get("slot", 1)
        pts = [(xs_px[i], y(v)) for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)]
        if not pts:
            continue
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
        if s.get("line", True):
            path = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
            parts.append(f'<path class="line" d="{path}" stroke="var(--s{slot})"{dash}/>')
        idx = [i for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)]
        marks = idx if s.get("markers") == "all" else idx[-1:]
        hollow = set(s.get("hollow_points", ()))
        for i in marks:
            px, py = xs_px[i], y(s["y"][i])
            if i in hollow:
                parts.append(
                    f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4" fill="var(--surface)"'
                    f' stroke="var(--s{slot})"/>'
                )
            else:
                parts.append(f'<circle class="dot ring" cx="{px:.1f}" cy="{py:.1f}" r="4" fill="var(--s{slot})"/>')
        if end_labels:
            end_slots.append((
                pts[-1][1],
                s["name"],
                s["y"][[i for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)][-1]],
            ))
    if end_labels and end_slots:
        end_slots.sort()
        placed = []
        for py, name, v in end_slots:
            py = max(py, placed[-1] + 14) if placed else py
            placed.append(py)
            parts.append(
                f'<text class="endlabel" x="{width - m["right"] + 8}" y="{py + 4:.1f}">{esc(fmt_y(v))}'
                f" {esc(name)}</text>"
            )
    parts.append(f'<line class="cross" x1="0" x2="0" y1="{m["top"]}" y2="{height - m["bottom"]}" visibility="hidden"/>')
    parts.append("</svg>")
    fmt_t = fmt_table or fmt_y
    points = {
        "w": width,
        "h": height,
        "top": m["top"],
        "bottom": height - m["bottom"],
        "kind": "line",
        "points": [
            {
                "x": round(px, 1),
                "label": str(x_labels[i]),
                "rows": [
                    {
                        "name": s["name"],
                        "value": (
                            fmt_t(s["y"][i])
                            if i < len(s["y"]) and s["y"][i] is not None and np.isfinite(s["y"][i])
                            else "n/a"
                        ),
                        "slot": s.get("slot", 1),
                        "dashed": bool(s.get("dashed")),
                    }
                    for s in series
                ],
            }
            for i, px in enumerate(xs_px)
        ],
    }
    keys = [dict(s, kind="dot") if not s.get("line", True) else s for s in series]
    return _figure(
        chart_id, title, subtitle, "".join(parts), _legend(keys), _table(x_label, x_labels, series, fmt_t), points, note
    )


def bar_chart(
    chart_id: str,
    title: str,
    subtitle: str,
    categories,
    series,
    fmt_y,
    x_label: str,
    refs=(),
    note: str = "",
    height: int = HEIGHT,
    value_labels: bool = True,
    y_min=None,
    y_max=None,
) -> str:
    """Grouped vertical bars, positive or negative, from one baseline at zero.
    series: dicts with name, y (one value per category) and slot."""
    m = dict(MARGIN)
    m["right"] = 24 if not refs else 132
    width = WIDTH
    vals = [v for s in series for v in s["y"] if v is not None and np.isfinite(v)] + [0.0]
    vals += [r["value"] for r in refs]
    ticks = nice_ticks(min(vals) if y_min is None else y_min, max(vals) if y_max is None else y_max)
    y = Scale(ticks[0], ticks[-1], height - m["bottom"], m["top"])
    n, k = len(categories), len(series)
    band = (width - m["left"] - m["right"]) / max(n, 1)
    bar_w = min(24.0, (band * 0.7 - 2 * (k - 1)) / max(k, 1))
    group_w = k * bar_w + 2 * (k - 1)
    centers = [m["left"] + band * (i + 0.5) for i in range(n)]
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(centers, [str(c) for c in categories], ticks, y, fmt_y, width, height, m)
    zero = y(0.0)
    for j, s in enumerate(series):
        slot = s.get("slot", j + 1)
        for i, v in enumerate(s["y"]):
            if v is None or not np.isfinite(v) or v == 0:
                continue
            x0 = centers[i] - group_w / 2 + j * (bar_w + 2)
            top, bot = (y(v), zero) if v > 0 else (zero, y(v))
            h = max(bot - top, 0.5)
            r = min(4.0, h, bar_w / 2)
            if v > 0:
                d = (
                    f"M{x0:.1f},{bot:.1f} V{top + r:.1f} Q{x0:.1f},{top:.1f} {x0 + r:.1f},{top:.1f}"
                    f" H{x0 + bar_w - r:.1f} Q{x0 + bar_w:.1f},{top:.1f} {x0 + bar_w:.1f},{top + r:.1f} V{bot:.1f} Z"
                )
            else:
                d = (
                    f"M{x0:.1f},{top:.1f} V{bot - r:.1f} Q{x0:.1f},{bot:.1f} {x0 + r:.1f},{bot:.1f}"
                    f" H{x0 + bar_w - r:.1f} Q{x0 + bar_w:.1f},{bot:.1f} {x0 + bar_w:.1f},{bot - r:.1f} V{top:.1f} Z"
                )
            parts.append(f'<path class="bar" d="{d}" fill="var(--s{slot})"/>')
            if value_labels and k <= 3 and n <= 12:
                ly = top - 5 if v > 0 else bot + 13
                parts.append(
                    f'<text class="barlabel" x="{x0 + bar_w / 2:.1f}" y="{ly:.1f}"'
                    f' text-anchor="middle">{esc(fmt_y(v))}</text>'
                )
    parts.append(f'<line class="axis" x1="{m["left"]}" x2="{width - m["right"]}" y1="{zero:.1f}" y2="{zero:.1f}"/>')
    for r in refs:
        py = y(r["value"])
        parts.append(f'<line class="ref" x1="{m["left"]}" x2="{width - m["right"]}" y1="{py:.1f}" y2="{py:.1f}"/>')
        parts.append(f'<text class="reflabel" x="{width - m["right"] + 6}" y="{py + 4:.1f}">{esc(r["label"])}</text>')
    parts.append(
        f'<rect class="band" x="0" y="{m["top"]}" width="0" height="{height - m["top"] - m["bottom"]}"'
        ' visibility="hidden"/>'
    )
    parts.append("</svg>")
    points = {
        "w": width,
        "h": height,
        "top": m["top"],
        "bottom": height - m["bottom"],
        "kind": "bar",
        "band": round(band, 1),
        "points": [
            {
                "x": round(c, 1),
                "label": str(categories[i]),
                "rows": [
                    {
                        "name": s["name"],
                        "value": fmt_y(s["y"][i]) if s["y"][i] is not None and np.isfinite(s["y"][i]) else "n/a",
                        "slot": s.get("slot", j + 1),
                        "dashed": False,
                    }
                    for j, s in enumerate(series)
                ],
            }
            for i, c in enumerate(centers)
        ],
    }
    legend = _legend([dict(s, kind="bar") for s in series])
    return _figure(
        chart_id, title, subtitle, "".join(parts), legend, _table(x_label, categories, series, fmt_y), points, note
    )


def dot_chart(
    chart_id: str,
    title: str,
    subtitle: str,
    categories,
    series,
    fmt_y,
    x_label: str,
    note: str = "",
    height: int = HEIGHT,
    y_min=None,
    y_max=None,
    connect: bool = True,
) -> str:
    """Markers per category for a few series, side by side within each
    category, optionally joined by thin lines. series: name, y, slot, hollow."""
    m = dict(MARGIN)
    m["right"] = 24
    width = WIDTH
    vals = [v for s in series for v in s["y"] if v is not None and np.isfinite(v)]
    ticks = nice_ticks(min(vals) if y_min is None else y_min, max(vals) if y_max is None else y_max)
    y = Scale(ticks[0], ticks[-1], height - m["bottom"], m["top"])
    n, k = len(categories), len(series)
    band = (width - m["left"] - m["right"]) / max(n, 1)
    centers = [m["left"] + band * (i + 0.5) for i in range(n)]
    offset = min(14.0, band / (k + 2))
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(centers, [str(c) for c in categories], ticks, y, fmt_y, width, height, m)
    parts.append(
        f'<line class="axis" x1="{m["left"]}" x2="{width - m["right"]}" y1="{height - m["bottom"]:.1f}"'
        f' y2="{height - m["bottom"]:.1f}"/>'
    )
    for j, s in enumerate(series):
        slot = s.get("slot", j + 1)
        dx = (j - (k - 1) / 2) * offset
        pts = [(centers[i] + dx, y(v)) for i, v in enumerate(s["y"]) if v is not None and np.isfinite(v)]
        if connect and len(pts) > 1:
            path = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
            parts.append(f'<path class="line thin" d="{path}" stroke="var(--s{slot})"/>')
        for px, py in pts:
            if s.get("hollow"):
                parts.append(
                    f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="var(--surface)"'
                    f' stroke="var(--s{slot})"/>'
                )
            else:
                parts.append(f'<circle class="dot ring" cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="var(--s{slot})"/>')
    parts.append(
        f'<rect class="band" x="0" y="{m["top"]}" width="0" height="{height - m["top"] - m["bottom"]}"'
        ' visibility="hidden"/>'
    )
    parts.append("</svg>")
    points = {
        "w": width,
        "h": height,
        "top": m["top"],
        "bottom": height - m["bottom"],
        "kind": "bar",
        "band": round(band, 1),
        "points": [
            {
                "x": round(c, 1),
                "label": str(categories[i]),
                "rows": [
                    {
                        "name": s["name"],
                        "value": fmt_y(s["y"][i]) if s["y"][i] is not None and np.isfinite(s["y"][i]) else "n/a",
                        "slot": s.get("slot", j + 1),
                        "dashed": False,
                    }
                    for j, s in enumerate(series)
                ],
            }
            for i, c in enumerate(centers)
        ],
    }
    legend = _legend([dict(s, kind="dot") for s in series])
    return _figure(
        chart_id, title, subtitle, "".join(parts), legend, _table(x_label, categories, series, fmt_y), points, note
    )


def stack(weights, names, label: str = "") -> str:
    """One allocation as a bar of colored segments, with the share under each
    segment that is wide enough to carry it."""
    parts, marks = [], []
    text = ", ".join(f"{n} {w * 100:.0f}%" for n, w in zip(names, weights) if w > 0.0005)
    for i, w in enumerate(weights):
        if w > 0.0005:
            parts.append(
                f'<i style="flex:{w * 100:.2f} 0 0;background:var(--s{i + 1})" title="{esc(names[i])}'
                f' {w * 100:.1f}%"></i>'
            )
            marks.append(f'<b style="flex:{w * 100:.2f} 0 0">{f"{w * 100:.0f}" if w >= 0.045 else ""}</b>')
    return (
        f'<span class="stack" role="img" aria-label="{esc((label + ": " if label else "") + text)}"><span'
        f' class="fill">{"".join(parts)}</span><span class="marks" aria-hidden="true">{"".join(marks)}</span></span>'
    )


def area_chart(
    chart_id: str,
    title: str,
    subtitle: str,
    x_labels,
    names,
    values,
    fmt_y,
    x_label: str,
    tick_every: int = 1,
    tick_labels=None,
    note: str = "",
    height: int = HEIGHT,
) -> str:
    """Stacked areas that add up to one, for weights through time. values is
    periods by series."""
    v = np.asarray(values, dtype=float)
    m = {**MARGIN, "right": 24}
    n = len(v)
    y = Scale(0.0, 1.0, height - m["bottom"], m["top"])
    x = Scale(0, max(n - 1, 1), m["left"], WIDTH - m["right"])
    xs = [x(i) for i in range(n)]
    shown = (
        tick_labels
        if tick_labels is not None
        else [lab if i % tick_every == 0 else "" for i, lab in enumerate(x_labels)]
    )
    parts = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{esc(title)}">']
    parts += _axes(xs, shown, [0, 0.25, 0.5, 0.75, 1.0], y, fmt_y, WIDTH, height, m)
    top = np.cumsum(v, axis=1)
    bottom = top - v
    for j in range(v.shape[1]):
        if v[:, j].max() < 0.0005:
            continue
        up = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{y(t):.1f}" for i, (px, t) in enumerate(zip(xs, top[:, j])))
        down = " ".join(f"L{px:.1f},{y(b):.1f}" for px, b in zip(reversed(xs), bottom[::-1, j]))
        parts.append(f'<path class="area" d="{up} {down} Z" fill="var(--s{j + 1})"/>')
    parts.append(
        f'<line class="cross" x1="0" x2="0" y1="{m["top"]}" y2="{height - m["bottom"]}" visibility="hidden"/></svg>'
    )
    points = {
        "w": WIDTH,
        "h": height,
        "top": m["top"],
        "bottom": height - m["bottom"],
        "kind": "line",
        "points": [
            {
                "x": round(px, 1),
                "label": str(x_labels[i]),
                "rows": [
                    {"name": names[j], "value": fmt_y(v[i, j]), "slot": j + 1, "dashed": False}
                    for j in range(v.shape[1])
                ],
            }
            for i, px in enumerate(xs)
        ],
    }
    series = [{"name": names[j], "y": v[:, j], "slot": j + 1, "kind": "bar"} for j in range(v.shape[1])]
    return _figure(
        chart_id,
        title,
        subtitle,
        "".join(parts),
        _legend(series),
        _table(x_label, x_labels, series, fmt_y),
        points,
        note,
    )


def mix_chart(chart_id: str, title: str, subtitle: str, rows, names, x_label: str, note: str = "") -> str:
    """Several allocations as horizontal bars, one under the other. rows are
    (name, weights) pairs, and the share is printed under each segment."""
    left, right, step, tall = 196, 16, 38, 15
    height = step * len(rows) + 8
    x = Scale(0.0, 1.0, left, WIDTH - right)
    parts = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{esc(title)}">']
    for i, (name, weights) in enumerate(rows):
        top, at = 6 + step * i, 0.0
        parts.append(f'<text class="rowlabel" x="{left - 12}" y="{top + 12}" text-anchor="end">{esc(name)}</text>')
        for j, w in enumerate(weights):
            if w > 0.0005:
                x0, x1 = x(at), x(at + w)
                parts.append(
                    f'<rect x="{x0 + (1 if at else 0):.1f}" y="{top}"'
                    f' width="{max(x1 - x0 - (2 if at + w < 0.9995 else 1), 1):.1f}" height="{tall}" rx="2"'
                    f' fill="var(--s{j + 1})"/>'
                )
                if w >= 0.025:
                    parts.append(
                        f'<text class="barlabel" x="{(x0 + x1) / 2:.1f}" y="{top + tall + 12}"'
                        f' text-anchor="middle">{w * 100:.0f}</text>'
                    )
                at += w
    parts.append("</svg>")
    points = {
        "w": WIDTH,
        "h": height,
        "top": 0,
        "bottom": height,
        "kind": "row",
        "left": left,
        "points": [
            {
                "x": left,
                "y": 6 + step * i + 10,
                "label": str(name),
                "rows": [
                    {"name": names[j], "value": f"{w * 100:.1f}%", "slot": j + 1, "dashed": False}
                    for j, w in enumerate(weights)
                    if w > 0.0005
                ],
            }
            for i, (name, weights) in enumerate(rows)
        ],
    }
    series = [
        {"name": n, "y": [weights[j] for _, weights in rows], "slot": j + 1, "kind": "bar"} for j, n in enumerate(names)
    ]
    return _figure(
        chart_id,
        title,
        subtitle,
        "".join(parts),
        _legend(series),
        _table(x_label, [name for name, _ in rows], series, lambda v: f"{v * 100:.1f}%"),
        points,
        note,
    )


def range_chart(
    chart_id: str,
    title: str,
    subtitle: str,
    rows,
    fmt,
    x_label: str,
    value_name: str,
    before_name: str = "",
    note: str = "",
) -> str:
    """One line per item with its allowed range, its target and where it is.
    rows: dicts with name, low, high, target, value and optional before."""
    m = {"top": 10, "right": 32, "bottom": 34, "left": 118}
    step = 40
    height = m["top"] + step * len(rows) + m["bottom"]
    ticks = nice_ticks(0.0, max(max(r["high"], r["value"], r.get("before") or 0.0) for r in rows), 6)
    x = Scale(ticks[0], ticks[-1], m["left"], WIDTH - m["right"])
    parts = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{esc(title)}">']
    for t in ticks:
        parts.append(
            f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{m["top"]}" y2="{height - m["bottom"]}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x(t):.1f}" y="{height - m["bottom"] + 18}"'
            f' text-anchor="middle">{esc(fmt(t))}</text>'
        )
    for i, r in enumerate(rows):
        cy = m["top"] + step * (i + 0.5)
        parts.append(
            f'<text class="rowlabel" x="{m["left"] - 12}" y="{cy + 4:.1f}" text-anchor="end">{esc(r["name"])}</text>'
        )
        parts.append(
            f'<rect class="room" x="{x(r["low"]):.1f}" y="{cy - 7:.1f}"'
            f' width="{max(x(r["high"]) - x(r["low"]), 1):.1f}" height="14" rx="4"/>'
        )
        parts.append(
            f'<line class="target" x1="{x(r["target"]):.1f}" x2="{x(r["target"]):.1f}" y1="{cy - 10:.1f}"'
            f' y2="{cy + 10:.1f}"/>'
        )
        if r.get("before") is not None:
            parts.append(
                f'<circle class="dot" cx="{x(r["before"]):.1f}" cy="{cy:.1f}" r="4.5" fill="var(--surface)"'
                ' stroke="var(--s1)"/>'
            )
        parts.append(f'<circle class="dot ring" cx="{x(r["value"]):.1f}" cy="{cy:.1f}" r="5" fill="var(--s1)"/>')
    parts.append(
        f'<rect class="band" x="0" y="0" width="0" height="{height - m["bottom"]}" visibility="hidden"/></svg>'
    )
    keys = [
        '<span class="key"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5"'
        f' fill="var(--s1)"/></svg>{esc(value_name)}</span>'
    ]
    if before_name:
        keys.append(
            '<span class="key"><svg width="12" height="12" aria-hidden="true"><circle cx="6" cy="6" r="4.5"'
            f' fill="var(--surface)" stroke="var(--s1)" stroke-width="2"/></svg>{esc(before_name)}</span>'
        )
    keys.append(
        '<span class="key"><svg width="12" height="14" aria-hidden="true"><line class="target" x1="6" x2="6" y1="0"'
        ' y2="14"/></svg>Target</span>'
    )
    keys.append(
        '<span class="key"><svg width="18" height="12" aria-hidden="true"><rect class="room" width="18" height="12"'
        ' rx="4"/></svg>Allowed range</span>'
    )
    columns = [
        {"name": "Target", "y": [r["target"] for r in rows]},
        {"name": "Lowest allowed", "y": [r["low"] for r in rows]},
        {"name": "Highest allowed", "y": [r["high"] for r in rows]},
    ]
    if before_name:
        columns.append({"name": before_name, "y": [r["before"] for r in rows]})
    columns.append({"name": value_name, "y": [r["value"] for r in rows]})
    points = {
        "w": WIDTH,
        "h": height,
        "top": m["top"],
        "bottom": height - m["bottom"],
        "kind": "row",
        "left": m["left"],
        "points": [
            {
                "x": round(x(r["value"]), 1),
                "y": m["top"] + step * (i + 0.5),
                "label": r["name"],
                "rows": [{"name": c["name"], "value": fmt(c["y"][i]), "slot": 0, "dashed": False} for c in columns],
            }
            for i, r in enumerate(rows)
        ],
    }
    return _figure(
        chart_id,
        title,
        subtitle,
        "".join(parts),
        f'<div class="legend">{"".join(keys)}</div>',
        _table(x_label, [r["name"] for r in rows], columns, fmt),
        points,
        note,
    )


def xy_chart(
    chart_id: str,
    title: str,
    subtitle: str,
    lines,
    dots,
    fmt_x,
    fmt_y,
    x_title: str,
    y_title: str,
    note: str = "",
    height: int = 380,
    extra: str = "",
    y_min=None,
    y_max=None,
    x_min=None,
    x_max=None,
) -> str:
    """Lines and labeled dots on two numeric axes. lines: name, x, y, slot,
    dashed. dots: name, x, y, hollow, and side ('left', 'right', 'above',
    'below' or None for no label). The legend names the lines."""
    m = {"top": 16, "right": 28, "bottom": 52, "left": 60}
    xs = [v for s in lines for v in s["x"]] + [d["x"] for d in dots]
    ys = [v for s in lines for v in s["y"]] + [d["y"] for d in dots]
    tx, ty = nice_ticks(min(xs) if x_min is None else x_min, max(xs) if x_max is None else x_max, 7), nice_ticks(
        min(ys) if y_min is None else y_min, max(ys) if y_max is None else y_max, 6
    )
    x, y = Scale(tx[0], tx[-1], m["left"], WIDTH - m["right"]), Scale(ty[0], ty[-1], height - m["bottom"], m["top"])
    parts = [f'<svg viewBox="0 0 {WIDTH} {height}" role="img" aria-label="{esc(title)}">']
    for t in ty:
        parts.append(
            f'<line class="grid" x1="{m["left"]}" x2="{WIDTH - m["right"]}" y1="{y(t):.1f}" y2="{y(t):.1f}"/><text'
            f' class="tick" x="{m["left"] - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{esc(fmt_y(t))}</text>'
        )
    for t in tx:
        parts.append(
            f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{m["top"]}" y2="{height - m["bottom"]}"/><text'
            f' class="tick" x="{x(t):.1f}" y="{height - m["bottom"] + 18}" text-anchor="middle">{esc(fmt_x(t))}</text>'
        )
    parts.append(
        f'<text class="axislabel" x="{(m["left"] + WIDTH - m["right"]) / 2:.0f}" y="{height - 10}"'
        f' text-anchor="middle">{esc(x_title)}</text>'
    )
    parts.append(
        f'<text class="axislabel" x="{-(m["top"] + height - m["bottom"]) / 2:.0f}" y="14" text-anchor="middle"'
        f' transform="rotate(-90)">{esc(y_title)}</text>'
    )
    for s in lines:
        path = " ".join(
            f"{'M' if i == 0 else 'L'}{x(a):.1f},{y(b):.1f}" for i, (a, b) in enumerate(zip(s["x"], s["y"]))
        )
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
        parts.append(f'<path class="line" d="{path}" stroke="var(--s{s["slot"]})"{dash}/>')
    offsets = {
        "right": (9, 4, "start"),
        "left": (-9, 4, "end"),
        "above": (0, -10, "middle"),
        "below": (0, 19, "middle"),
    }
    for d in dots:
        px, py = x(d["x"]), y(d["y"])
        fill, stroke = ("var(--surface)", "var(--ink-2)") if d.get("hollow") else ("var(--ink)", "var(--surface)")
        parts.append(f'<circle class="dot" cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{fill}" stroke="{stroke}"/>')
        if d.get("side"):
            dx, dy, anchor = offsets[d["side"]]
            parts.append(
                f'<text class="dotlabel" x="{px + dx:.1f}" y="{py + dy:.1f}"'
                f' text-anchor="{anchor}">{esc(d.get("short") or d["name"])}</text>'
            )
    parts.append(f'<circle class="halo" r="8" cx="0" cy="0" visibility="hidden"/>{extra}</svg>')
    points = {
        "w": WIDTH,
        "h": height,
        "top": m["top"],
        "bottom": height - m["bottom"],
        "kind": "xy",
        "x": [tx[0], tx[-1], m["left"], WIDTH - m["right"]],
        "y": [ty[0], ty[-1], height - m["bottom"], m["top"]],
        "points": [
            {
                "x": round(x(d["x"]), 1),
                "y": round(y(d["y"]), 1),
                "label": d["name"],
                "rows": [
                    {"name": y_title, "value": fmt_y(d["y"]), "slot": 0, "dashed": False},
                    {"name": x_title, "value": fmt_x(d["x"]), "slot": 0, "dashed": False},
                ],
            }
            for d in dots
        ],
    }
    head = f"<th>{esc(x_title)}</th><th>{esc(y_title)}</th>"
    body = "".join(
        f'<tr><th scope="row">{esc(d["name"])}</th><td>{esc(fmt_x(d["x"]))}</td><td>{esc(fmt_y(d["y"]))}</td></tr>'
        for d in dots
    )
    table = (
        '<details class="numbers"><summary>Show the numbers</summary><div'
        f' class="scroll"><table><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table></div></details>'
    )
    return _figure(chart_id, title, subtitle, "".join(parts), _legend(lines), table, points, note)
