import json
import re
from dataclasses import replace
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from asset_allocation import analysis, charts, chooser, report, sections, text
from asset_allocation.cli import main
from asset_allocation.measures import MEASURES
from asset_allocation.policy import CLASSES


class Page(HTMLParser):
    """Collects the visible words, the tags left open and every address."""

    VOID = {"meta", "input", "br", "link", "img", "hr"}

    def __init__(self):
        super().__init__()
        self.open, self.words, self.addresses, self.ids, self.wrong = [], [], [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.addresses += [a[k] for k in ("src", "href") if a.get(k)]
        if a.get("id"):
            self.ids.append(a["id"])
        if tag not in self.VOID and tag not in ("rect", "line", "path", "circle"):
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        a = dict(attrs)
        self.addresses += [a[k] for k in ("src", "href") if a.get(k)]

    def handle_endtag(self, tag):
        if tag in ("rect", "line", "path", "circle"):
            return
        if not self.open or self.open.pop() != tag:
            self.wrong.append(tag)

    def handle_data(self, data):
        if self.open and self.open[-1] not in ("script", "style"):
            self.words.append(data)


@pytest.fixture(scope="module")
def page(recent, answers, loaded, tmp_path_factory):
    out = tmp_path_factory.mktemp("output")
    path = report.write(recent, loaded[1], answers, out)
    p = Page()
    p.feed(path.read_text(encoding="utf-8"))
    p.html, p.folder = path.read_text(encoding="utf-8"), out
    p.text = " ".join(" ".join(p.words).split())
    return p


def test_numbers_and_names_are_written_plainly():
    assert text.pct(0.0685) == "6.9%" and text.pct(-0.0004, 1) == "0.0%" and text.pct(float("nan")) == "n/a"
    assert (
        text.points(0.012, 1, True) == "+1.2"
        and text.points(0.0004, 1, True) == "0.0"
        and text.points_word(0.01) == "1.0 point"
        and text.points_word(0.02) == "2.0 points"
    )
    assert text.listed(["a"]) == "a" and text.listed(["a", "b", "c"]) == "a, b and c"
    assert text.day("2026-12-02") == "December 2, 2026" and text.month("2026-12") == "December 2026"
    assert (
        text.mix([0.49, 0.23, 0.05, 0.20, 0.03, 0.0], CLASSES)
        == "49% equities, 23% bonds, 5% TIPS, 20% REITs and 3% commodities"
    )
    assert text.moves([0.5, 0.3, 0.2], [0.4, 0.395, 0.205], ["Equities", "Bonds", "TIPS"]) == "+10 equities, -10 bonds"
    assert text.lower("Long Treasuries") == "long Treasuries" and text.lower("REITs") == "REITs"


def test_ticks_are_round_and_cover_the_data():
    assert charts.nice_ticks(0.0, 0.23) == [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
    ticks = charts.nice_ticks(-0.041, 0.087)
    assert ticks[0] <= -0.041 and ticks[-1] >= 0.087


def test_a_stack_skips_zeros_and_names_every_part():
    s = charts.stack([0.6, 0.4, 0, 0, 0, 0], CLASSES)
    assert s.count("<i ") == 2 and 'aria-label="Equities 60%, Bonds 40%"' in s


def test_names_cannot_break_out_of_a_chart():
    c = charts.bar_chart("x", "<b>T</b>", "s", ["</script>"], [{"name": "a", "y": [1.0]}], str, "c")
    assert "<b>T</b>" not in c and c.count("</script>") == 1


def test_the_page_is_well_formed_and_complete(page):
    assert not page.wrong and not page.open
    assert len(page.ids) == len(set(page.ids))
    for key, title in report.SECTIONS:
        assert key in page.ids and title in page.text
    assert page.html.count('<figure class="chart"') == 10


def test_the_page_loads_nothing_from_the_network(page):
    outside = {a for a in page.addresses if not a.startswith("#")}
    assert outside == {"https://sswnair.github.io"}
    assert "@import" not in page.html and "url(" not in page.html


def test_the_words_are_plain(page):
    assert "nan" not in re.findall(r"[a-z]+", page.text.lower())
    assert "\u2014" not in page.text and "\u2013" not in page.text
    assert "None" not in page.text and "{" not in page.text
    assert "not investment advice" in page.text and "CFA Institute does not endorse" in page.text


def test_the_chooser_carries_the_numbers_of_the_run(page, recent, answers):
    found = re.search(r'id="chooser-data">(.*?)</script>', page.html, re.S)
    data = json.loads(found.group(1))
    assert [r["key"] for r in data["rows"]] == list(recent.approaches)
    for r in data["rows"]:
        a = recent.approaches[r["key"]]
        assert r["today"] == pytest.approx(a.today.tolist(), abs=1e-5)
        assert sum(f[1] for f in r["funds"]) == pytest.approx(1.0, abs=1e-4)
        assert r["m"]["sharpe"] == pytest.approx(recent.table.loc[r["key"], "sharpe"], abs=1e-5)
        assert r["m"]["compound"] == pytest.approx(answers.offers[r["key"]].compound, abs=1e-5)
        assert len(r["held"]) == len(data["months"]) * len(CLASSES) and len(r["growth"]) == len(recent.monthly) + 1
        assert len(data["months"]) >= len(r["growth"])
    assert set(MEASURES) <= set(data["measures"])
    # The script ranks by goal only the kinds whose weights stay put, and has to know them by the same names.
    steady = set(re.findall(r"([A-Z][A-Za-z-]+)'?: true", re.search(r"STEADY = \{(.*?)\}", page.html).group(1)))
    assert steady == {"Policy", "Long-term"} and steady < {r["kind"] for r in data["rows"]} == set(text.KIND_NAMES)
    for sets in data["curves"].values():
        for curve in sets.values():
            c = np.array(curve)
            assert (np.diff(c[:, 0]) > -1e-9).all() and c[:, 3:].sum(axis=1) == pytest.approx(np.ones(len(c)), abs=1e-4)


def test_the_list_is_there_without_a_script(page, recent):
    rows = re.findall(r'<li data-key="(\w+)">', page.html)
    ranked = recent.table.drop(index="benchmark")["sharpe"].astype(float).sort_values(ascending=False)
    assert sorted(rows) == sorted(recent.approaches) and rows[0] == ranked.index[0]


def test_every_approach_is_described(recent):
    texts = chooser.describe(recent)
    assert set(texts) == set(recent.approaches) and all(t.endswith(".") and len(t) < 330 for t in texts.values())


def test_the_files_behind_the_report(page, recent, loaded):
    names = {p.name for p in page.folder.iterdir()}
    assert {
        "report.html",
        "summary.json",
        "allocations.csv",
        "measures.csv",
        "monthly_returns.csv",
        "weights_by_month.csv",
        "frontier.csv",
        "rebalancing.csv",
    } <= names
    s = json.loads((page.folder / "summary.json").read_text())
    assert s["data_as_of"]["prices"] == "2026-12-22" and s["data_as_of"]["calpers_assumptions"] == "2025-12-31"
    assert set(s["approaches"]) == set(recent.approaches)
    assert s["rules"]["tried"] == 13 and 0 <= s["rules"]["ahead"] <= 13 and s["month_ago"] < s["data_as_of"]["prices"]
    assert sum(s["approaches"]["tilts"]["weights"].values()) == pytest.approx(1.0, abs=1e-5)
    assert [d["fund"] for d in s["late_dividends"]] == ["IXP", "RXI", "VT"]
    table = pd.read_csv(page.folder / "allocations.csv", index_col=0)
    assert table[list(CLASSES)].sum(axis=1).tolist() == pytest.approx([1.0] * len(table), abs=1e-5)


def test_late_dividends_are_pointed_out(page):
    assert "Yahoo Finance shows no dividend yet this month for IXP" in page.text and "VT (0.8%)" in page.text


def test_what_changed_names_only_real_moves(page, recent, answers):
    section = page.html[page.html.index("What changed since") :].split("<h2")[0]
    moved = [
        k for k, a in recent.approaches.items() if np.abs(a.today - answers.before.approaches[k].today).max() >= 0.01
    ]
    for k in moved:
        assert text.label(recent.approaches[k]) in section
    assert section.count("<tr>") - 1 >= len(moved)


def test_the_words_follow_the_numbers(recent, answers, loaded, monkeypatch):
    """Turns a few results around and checks that the sentences turn too."""
    side = {**loaded[1], "late": loaded[1]["late"].iloc[:0]}
    drift = answers.drift.copy()
    drift.attrs = answers.drift.attrs
    drift.loc["Equities", ["today", "breach"]] = [0.60, True]
    launch = pd.Timestamp("2026-06-30")
    monkeypatch.setattr(sections, "LAUNCH", launch)
    changed = replace(
        answers,
        drift=drift,
        law={**answers.law, "skill": 0.2, "skill_t": 3.0},
        launch=analysis.since(recent, launch),
        before=recent,
        sector_test={**answers.sector_test, "tilt": -0.004, "t": -2.5},
    )
    page = report.render(recent, side, changed)
    assert "shows no dividend yet this month" not in page
    assert "equities would now be outside the range" in page and "no trade is needed" not in page
    assert "has had some skill" in page and "had no measurable skill" not in page
    assert "Since the rules were fixed, June 30, 2026" in page
    assert "No approach moved a class by a point or more" in page
    assert "The tilting itself cost 0.4 points" in page and "more than luck alone usually gives" in page


def test_the_command_line_reports_missing_data(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["run", "--cache", str(tmp_path), "--out", str(tmp_path / "out")])
    assert main(["run", "--sample", "--data", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err
