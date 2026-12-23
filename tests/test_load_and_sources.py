import gzip
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from asset_allocation import load, sources
from asset_allocation.market import ALL

FEED = Path(__file__).parent / "fixtures" / "world_20261221.json.gz"


# -- loading -----------------------------------------------------------------


def frame(closes, adjusted, start="2026-03-02"):
    return pd.DataFrame({"Close": closes, "Adj Close": adjusted}, index=pd.bdate_range(start, periods=len(closes)))


def test_returns_come_from_adjusted_closes_and_stop_before_today():
    prices = {t: frame([100, 99, 99, 50], [98, 99, 99, 50]) for t in ALL}
    r = load.fund_returns(prices, before=pd.Timestamp("2026-03-05"))
    # A close of 100, then 99 after a dividend of 1: the adjusted close goes from 98 to 99, up 1.0204%.
    assert r["VT"].tolist() == pytest.approx([99 / 98 - 1, 0.0])


def test_a_missing_day_or_an_odd_jump_stops_the_run():
    prices = {t: frame([100, 101, 102], [100, 101, 102]) for t in ALL}
    holes = {**prices, "GSG": prices["GSG"].drop(pd.Timestamp("2026-03-03"))}
    with pytest.raises(ValueError, match="March 03, 2026 for GSG"):
        load.fund_returns(holes, pd.Timestamp("2026-03-10"))
    jump = {**prices, "TIP": frame([100, 150, 150], [100, 150, 150])}
    with pytest.raises(ValueError, match="35% in TIP"):
        load.fund_returns(jump, pd.Timestamp("2026-03-10"))


def test_a_dividend_is_the_gap_between_the_two_returns():
    prices = {t: frame([100, 99, 99], [98.0, 99, 99]) for t in ALL}
    paid = load.dividends(prices, pd.Timestamp("2026-03-02"), pd.Timestamp("2026-03-04"))
    vt = paid[paid["fund"] == "VT"]
    # (99 / 98) / (99 / 100) - 1 = 1 / 98 / ... = 100 / 98 - 1 = 2.0408%.
    assert vt["date"].tolist() == [pd.Timestamp("2026-03-03")] and vt["income"].tolist() == pytest.approx(
        [100 / 98 - 1]
    )


def test_a_dividend_is_late_two_days_after_its_usual_date():
    days = ["2023-12-18", "2024-12-20", "2025-12-19"]
    paid = pd.DataFrame({"fund": "VT", "date": pd.to_datetime(days), "income": [0.007, 0.008, 0.009]})
    assert load.late_dividends(paid, pd.Timestamp("2026-12-21")).empty
    late = load.late_dividends(paid, pd.Timestamp("2026-12-22"))
    assert late["fund"].tolist() == ["VT"] and late["income"].iloc[0] == pytest.approx(0.008)
    here = pd.concat([paid, pd.DataFrame({"fund": ["VT"], "date": [pd.Timestamp("2026-12-18")], "income": [0.0078]})])
    assert load.late_dividends(here, pd.Timestamp("2026-12-22")).empty


def test_dividend_yield_by_hand():
    dates = pd.bdate_range("2026-03-02", periods=3)
    # Price 100, 100, 110 with a dividend of 1% of the price on the second day.
    returns = pd.Series([0.0, 0.01, 0.10], index=dates)
    paid = pd.DataFrame({"fund": ["VT"], "date": [dates[1]], "income": [0.01]})
    # 1 dollar over the last price of 110.
    assert load.dividend_yield(returns, paid, "VT") == pytest.approx(1 / 110)


def test_the_sample_says_how_current_it_is(loaded):
    data, side = loaded
    assert side["prices"] == pd.Timestamp("2026-12-22") and side["sectors"] == pd.Timestamp("2026-12-21")
    assert set(side["late"]["fund"]) == {"VT", "RXI", "IXP"}
    assert (
        0.01 < side["dividend_yield"] < 0.03 and 0.01 < side["breakeven"] < 0.04 and 0.01 < side["real_growth"] < 0.03
    )
    assert side["regions"].sum() == pytest.approx(1.0) and data.sectors.sum(axis=1).round(4).eq(1).all()


def test_the_cache_gives_the_same_dataset_as_the_sample(tmp_path, data_folder, loaded):
    """Writes the sample back as downloads, with prices that start at 100."""
    data, side = loaded
    sample = pd.read_csv(data_folder / "sample" / "dividends.csv", parse_dates=["date"])
    (tmp_path / "prices").mkdir()
    before = data.market.dates[0] - pd.Timedelta(days=1)
    for t in ALL:
        total = data.market.funds[t]
        income = sample[sample["fund"] == t].set_index("date")["income"].reindex(total.index).fillna(0.0)
        table = pd.DataFrame(
            {"Close": 100 * ((1 + total) / (1 + income)).cumprod(), "Adj Close": 100 * (1 + total).cumprod()}
        )
        table = pd.concat([pd.DataFrame({"Close": [100.0], "Adj Close": [100.0]}, index=[before]), table]).rename_axis(
            "Date"
        )
        table.to_csv(tmp_path / "prices" / f"{t}.csv")
    (tmp_path / "fred").mkdir()
    for name, file in (("DTB3", "rates"), ("T10YIE", "rates"), ("CPIAUCSL", "economy"), ("GDPPOT", "economy")):
        pd.read_csv(data_folder / "sample" / f"{file}.csv", index_col="date")[name].dropna().to_csv(
            tmp_path / "fred" / f"{name}.csv"
        )
    again, other = load.dataset(data_folder, tmp_path, today=pd.Timestamp("2026-12-23"))
    assert np.abs(again.market.funds.to_numpy() - data.market.funds.to_numpy()).max() < 1e-9
    assert other["dividend_yield"] == pytest.approx(side["dividend_yield"], rel=1e-3)
    assert set(other["late"]["fund"]) == set(side["late"]["fund"])


def test_an_empty_cache_says_what_to_do(tmp_path, data_folder):
    with pytest.raises(SystemExit, match="allocation download"):
        load.dataset(data_folder, tmp_path)


# -- downloading -------------------------------------------------------------


def feed() -> str:
    return gzip.decompress(FEED.read_bytes()).decode()


def test_the_real_ishares_feed_is_added_up_by_sector_and_region():
    when, sectors, regions = sources.parse_world(feed())
    assert when == pd.Timestamp("2026-12-21")
    assert sectors.sum() == pytest.approx(1.0) and regions.sum() == pytest.approx(1.0)
    assert sectors.idxmax() == "Technology" and len(sectors) == 11
    assert regions["United States"] > regions["Other developed"] > regions["Emerging"]


def test_a_feed_that_looks_wrong_is_refused():
    with pytest.raises(ValueError, match="not an iShares holdings feed"):
        sources.parse_world("<html>try later</html>")
    doc = json.loads(feed())
    points = doc["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]
    for name in ("sectorName", "countryOfRisk", "holdingPercent", "assetClass"):
        points[name]["value"] = points[name]["value"][:300]
    with pytest.raises(ValueError, match="incomplete"):
        sources.parse_world(json.dumps(doc))
    doc = json.loads(feed().replace("Information Technology", "Something New"))
    with pytest.raises(ValueError, match="sector name this program knows"):
        sources.parse_world(json.dumps(doc))


def test_fred_uses_the_api_and_falls_back_to_the_graph_download(monkeypatch):
    asked = []

    def answer(url, **_):
        asked.append(url)
        if "api.stlouisfed.org" in url:
            raise RuntimeError("busy")
        return b"observation_date,DTB3\n2026-12-18,3.50\n2026-12-21,.\n"

    monkeypatch.setattr(sources, "get", answer)
    s = sources.fred("DTB3", key="secret")
    assert s.tolist() == [3.50] and "api.stlouisfed.org" in asked[0] and "fredgraph.csv" in asked[1]
    monkeypatch.setattr(
        sources,
        "get",
        lambda url, **_: json.dumps(
            {"observations": [{"date": "2026-12-18", "value": "3.5"}, {"date": "2026-12-21", "value": "."}]}
        ).encode(),
    )
    assert sources.fred("DTB3", key="secret").index.tolist() == [pd.Timestamp("2026-12-18")]
    monkeypatch.setattr(sources, "get", lambda url, **_: b"<html></html>")
    with pytest.raises(Exception):
        sources.fred("DTB3", key="")


def test_a_download_cut_short_is_asked_for_again(monkeypatch):
    answers = [sources.http.client.IncompleteRead(b"half"), (gzip.compress(b"whole"), "gzip")]

    def flaky(*_, **__):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(sources, "_open", flaky)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    assert sources.get("https://fred.stlouisfed.org/") == b"whole" and not answers


def test_errors_never_show_the_api_key(monkeypatch):
    def refuse(*_, **__):
        raise sources.urllib.error.URLError("no route")

    monkeypatch.setattr(sources, "_open", refuse)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError) as err:
        sources.get("https://api.stlouisfed.org/fred/series/observations?series_id=DTB3&api_key=secret")
    assert "secret" not in str(err.value) and "3 tries" in str(err.value)


def test_prices_come_one_fund_at_a_time_and_are_asked_for_again(monkeypatch):
    dates = pd.bdate_range("2025-01-02", periods=300, tz="America/New_York")
    asked = []

    def download(ticker, **options):
        asked.append(ticker)
        assert options["threads"] is False and options["auto_adjust"] is False
        if asked.count("TLT") == 1 and ticker == "TLT":
            raise ConnectionError("try later")
        table = pd.DataFrame(
            {(name, ticker): np.arange(300.0) + 1 for name in ("Adj Close", "Close", "High")}, index=dates
        )
        table.iloc[-1] = np.nan  # a day with no close yet
        return table

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=download))
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    got = sources.yahoo(("VT", "TLT"))
    assert asked == ["VT", "TLT", "TLT"]
    assert list(got["VT"].columns) == ["Close", "Adj Close"] and len(got["VT"]) == 299 and got["VT"].index.tz is None
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda ticker, **_: pd.DataFrame()))
    with pytest.raises(RuntimeError, match="no history for VT"):
        sources.yahoo(("VT",))


def test_only_the_missing_month_ends_are_asked_for():
    known = pd.DataFrame({"a": [1.0]}, index=[pd.Timestamp("2026-09-30")])
    asked = sources.month_ends_missing(known, pd.Timestamp("2026-12-22"))
    assert [f"{d:%Y-%m-%d}" for d in asked] == ["2026-10-30", "2026-11-30"]


def test_a_source_that_fails_does_not_stop_the_others(monkeypatch, tmp_path, data_folder):
    monkeypatch.setattr(sources, "yahoo", lambda: {t: frame([1.0, 2.0], [1.0, 2.0]) for t in ALL})
    monkeypatch.setattr(sources, "fred", lambda name: pd.Series([3.5], index=[pd.Timestamp("2026-12-21")], name=name))

    def down(when=None):
        raise RuntimeError("ishares.com answered 503")

    monkeypatch.setattr(sources, "world_index", down)
    on_file = pd.read_csv(data_folder / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True)
    said = []
    with pytest.raises(RuntimeError, match="iShares: ishares.com answered 503"):
        sources.download(tmp_path, on_file, log=said.append, today=pd.Timestamp("2026-12-22"))
    assert (tmp_path / "prices" / "VT.csv").exists() and (tmp_path / "fred" / "GDPPOT.csv").exists()
    assert any("failed" in s for s in said)


def test_a_new_day_of_sector_weights_is_added(monkeypatch, tmp_path, data_folder):
    monkeypatch.setattr(sources, "yahoo", lambda: {t: frame([1.0, 2.0], [1.0, 2.0]) for t in ALL})
    monkeypatch.setattr(sources, "fred", lambda name: pd.Series([3.5], index=[pd.Timestamp("2026-12-21")], name=name))
    _, sectors, regions = sources.parse_world(feed())
    monkeypatch.setattr(
        sources, "world_index", lambda when=None: (when or pd.Timestamp("2027-01-05"), sectors, regions)
    )
    on_file = pd.read_csv(data_folder / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True)
    sources.download(tmp_path, on_file, log=lambda s: None, today=pd.Timestamp("2027-01-06"))
    saved = pd.read_csv(tmp_path / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True)
    assert [f"{d:%Y-%m-%d}" for d in saved.index[-3:]] == ["2026-12-21", "2026-12-31", "2027-01-05"]
    assert len(saved) == len(on_file) + 2 and saved.sum(axis=1).round(4).eq(1).all()

    # A month end that iShares does not answer for is skipped, and the latest day still comes in.
    def patchy(when=None):
        if when is not None:
            raise RuntimeError("ishares.com answered 404")
        return pd.Timestamp("2027-02-03"), sectors, regions

    monkeypatch.setattr(sources, "world_index", patchy)
    said = []
    sources.download(tmp_path, on_file, log=said.append, today=pd.Timestamp("2027-02-04"))
    saved = pd.read_csv(tmp_path / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True)
    assert saved.index[-1] == pd.Timestamp("2027-02-03") and any("none for January 29" in s for s in said)
