"""Downloads from public sources, cached in data/cache/.

This is the only module that touches the network. Each answer is checked
before it is kept, and a source that fails leaves its last copy in place.

Sources
    Yahoo Finance   Daily closes and adjusted closes of the index funds,
                    through yfinance. The adjusted close includes dividends.
    FRED            DTB3, the 3-month Treasury bill rate (Federal Reserve);
                    CPIAUCSL, consumer prices (Bureau of Labor Statistics);
                    T10YIE, the inflation rate priced into 10-year Treasuries
                    (St. Louis Fed); GDPPOT, potential real GDP with the
                    Congressional Budget Office's ten-year projection.
                    Through the API when FRED_API_KEY is set, else the graph
                    download.
    iShares         The holdings of the iShares MSCI ACWI UCITS ETF, by
                    company, with sector and country: the feed behind the
                    holdings table on ishares.com, for today and for past
                    month ends.

CalPERS' figures are not downloaded. They change when the board acts, and
are kept in data/calpers with the document and page of each one.
"""

from __future__ import annotations

import gzip
import http.client
import io
import json
import os
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .market import ALL

BROWSER = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)
RETRY = {429, 500, 502, 503, 504}
PRICE_START = "2007-12-01"
SERIES = ("DTB3", "CPIAUCSL", "T10YIE", "GDPPOT")
WORLD_FUND = 251850  # iShares MSCI ACWI UCITS ETF
FEED = (
    "https://www.ishares.com/varnish-api/uk-retail01-product-data/product-data/api/v2/get-product-data"
    "?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all&excludeContent=true&includeConfig=true"
    "&locale=en_CH&portfolioId={product}&targetSite=ch&userType=individual"
)
# Sector names as iShares writes them, today's and the ones used before 2018.
SECTOR_NAMES = {
    "Information Technology": "Technology",
    "Financials": "Financials",
    "Health Care": "Health care",
    "Industrials": "Industrials",
    "Consumer Discretionary": "Consumer discretionary",
    "Communication": "Communication",
    "Communication Services": "Communication",
    "Telecommunications": "Communication",
    "Telecommunication Services": "Communication",
    "Telecommunication": "Communication",
    "Consumer Staples": "Consumer staples",
    "Energy": "Energy",
    "Materials": "Materials",
    "Utilities": "Utilities",
    "Real Estate": "Real estate",
}
# MSCI's developed markets other than the United States.
DEVELOPED = {
    "Australia",
    "Austria",
    "Belgium",
    "Canada",
    "Denmark",
    "Finland",
    "France",
    "Germany",
    "Hong Kong",
    "Ireland",
    "Israel",
    "Italy",
    "Japan",
    "Netherlands",
    "New Zealand",
    "Norway",
    "Portugal",
    "Singapore",
    "Spain",
    "Sweden",
    "Switzerland",
    "United Kingdom",
}


def _context() -> ssl.SSLContext:
    try:
        import certifi  # comes with yfinance; Python on macOS has no root certificates of its own
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _open(request, timeout: float) -> tuple[bytes, str]:
    with urllib.request.urlopen(request, timeout=timeout, context=_context()) as response:
        return response.read(), response.headers.get("Content-Encoding", "")


def get(url: str, tries: int = 3, timeout: float = 60.0) -> bytes:
    """The body at a URL, asked for again when the server is busy. Messages
    leave out any API key."""
    shown = url.split("&api_key=")[0]
    last = ""
    for attempt in range(tries):
        try:
            body, encoding = _open(
                urllib.request.Request(url, headers={"User-Agent": BROWSER, "Accept-Encoding": "gzip"}), timeout
            )
            return gzip.decompress(body) if encoding == "gzip" else body
        except urllib.error.HTTPError as err:
            if err.code not in RETRY:
                raise RuntimeError(f"{shown} answered {err.code}") from None
            last = f"HTTP {err.code}"
        except (OSError, http.client.HTTPException) as err:  # no route, a timeout, or a download cut short
            last = str(getattr(err, "reason", err))
        if attempt < tries - 1:
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"{shown} did not answer after {tries} tries ({last})")


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------


def fred(series: str, key: str | None = None) -> pd.Series:
    """One FRED series by date, in the units FRED uses."""
    key = key or os.environ.get("FRED_API_KEY", "").strip()
    if key:
        try:
            doc = json.loads(
                get(
                    f"https://api.stlouisfed.org/fred/series/observations?series_id={series}&file_type=json&api_key={key}"
                )
            )
            rows = pd.DataFrame(doc["observations"])
            return pd.Series(
                pd.to_numeric(rows["value"], errors="coerce").to_numpy(),
                index=pd.to_datetime(rows["date"]),
                name=series,
            ).dropna()
        except (RuntimeError, KeyError, ValueError):
            pass  # the graph download below
    frame = pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}")))
    if frame.shape[1] != 2 or frame.columns[1] != series:
        raise RuntimeError(f"FRED sent no {series} file")
    return pd.Series(
        pd.to_numeric(frame.iloc[:, 1], errors="coerce").to_numpy(), index=pd.to_datetime(frame.iloc[:, 0]), name=series
    ).dropna()


# ---------------------------------------------------------------------------
# iShares
# ---------------------------------------------------------------------------


def parse_world(text: str) -> tuple[pd.Timestamp, pd.Series, pd.Series]:
    """(date, sector weights, region weights) from the holdings feed. Cash,
    derivatives and the few companies without a usual sector name are left
    out, and the weights add up to one."""
    try:
        points = json.loads(text)["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"][
            "dataPointsByNameMap"
        ]
        when = pd.Timestamp(str(points["asOfDate"]["value"]))
        table = pd.DataFrame(
            {name: points[name]["value"] for name in ("sectorName", "countryOfRisk", "holdingPercent", "assetClass")}
        )
    except (KeyError, TypeError, ValueError) as err:
        raise ValueError(f"not an iShares holdings feed ({err})") from None
    table = table[table["assetClass"] == "Equity"]
    weight = pd.to_numeric(table["holdingPercent"], errors="coerce").fillna(0.0)
    if len(table) < 500 or not 90 < weight.sum() < 101:
        raise ValueError(f"the holdings look incomplete: {len(table)} companies, {weight.sum():.1f}% of the fund")
    sectors = weight.groupby(table["sectorName"].map(SECTOR_NAMES)).sum()
    if sectors.sum() < 0.9 * weight.sum():
        raise ValueError(f"only {sectors.sum() / weight.sum():.0%} of the fund has a sector name this program knows")
    region = table["countryOfRisk"].map(
        lambda c: "United States" if c == "United States" else "Other developed" if c in DEVELOPED else "Emerging"
    )
    regions = weight.groupby(region).sum()
    return when, sectors / sectors.sum(), regions / regions.sum()


def world_index(as_of: pd.Timestamp | None = None) -> tuple[pd.Timestamp, pd.Series, pd.Series]:
    """The world fund's split today, or on a past month end."""
    url = FEED.format(product=WORLD_FUND) + (f"&asOfDate={as_of:%Y%m%d}" if as_of is not None else "")
    return parse_world(get(url).decode("utf-8"))


# ---------------------------------------------------------------------------
# Yahoo Finance
# ---------------------------------------------------------------------------


def yahoo(tickers=ALL, start: str = PRICE_START, tries: int = 3) -> dict[str, pd.DataFrame]:
    """Daily Close and Adj Close of each fund. The funds are asked for one at a
    time, because yfinance's threaded download can fail on its own time zone
    cache, and each one again when Yahoo turns it away."""
    import yfinance  # imported here, so a run on saved data does not need it

    out = {}
    for ticker in tickers:
        frame, problem = pd.DataFrame(), "an empty answer"
        for attempt in range(tries):
            try:
                frame = yfinance.download(
                    ticker, start=start, auto_adjust=False, actions=False, progress=False, threads=False
                )
            except Exception as err:  # noqa: BLE001 - yfinance raises many kinds
                frame, problem = pd.DataFrame(), str(err)
            if frame is not None and len(frame) >= 250:
                break
            if attempt < tries - 1:
                time.sleep(5.0 * (attempt + 1))
        if frame is None or len(frame) < 250:
            raise RuntimeError(f"Yahoo Finance returned no history for {ticker} ({problem})")
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)
        frame = frame[["Close", "Adj Close"]].dropna()
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        out[ticker] = frame.rename_axis("Date")
    return out


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------


def month_ends_missing(known: pd.DataFrame, today: pd.Timestamp) -> list[pd.Timestamp]:
    """Business month ends after the last one on file and before today."""
    start = known.index.max() + pd.offsets.Day(1)
    return [d for d in pd.date_range(start, today - pd.offsets.Day(1), freq="BME")]


def download(cache: Path, sectors_on_file: pd.DataFrame, log=print, today: pd.Timestamp | None = None) -> None:
    """Fetches every source into the cache. One that fails does not stop the
    others; the failures are listed at the end."""
    today = today or pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    failed = []

    def attempt(name: str, step) -> None:
        try:
            log(f"{name}: {step()}")
        except Exception as err:  # noqa: BLE001 - say what failed and go on
            failed.append(f"{name}: {err}")
            log(f"{name}: failed ({err})")

    def prices() -> str:
        folder = cache / "prices"
        folder.mkdir(parents=True, exist_ok=True)
        histories = yahoo()
        for ticker, frame in histories.items():
            frame.to_csv(folder / f"{ticker}.csv")
        return f"{len(histories)} funds to {max(f.index[-1] for f in histories.values()):%B %d, %Y}"

    def series(name: str) -> str:
        s = fred(name)
        (cache / "fred").mkdir(parents=True, exist_ok=True)
        s.rename_axis("date").to_csv(cache / "fred" / f"{name}.csv")
        return f"to {s.index[-1]:%B %d, %Y}"

    def world() -> str:
        folder = cache / "ishares"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "sector_weights.csv"
        saved = pd.read_csv(path, index_col="date", parse_dates=True) if path.exists() else sectors_on_file.iloc[:0]
        both = pd.concat([sectors_on_file, saved]).pipe(lambda t: t[~t.index.duplicated(keep="last")]).sort_index()
        rows, skipped = [], []
        for when in month_ends_missing(both, today):
            try:
                date, sectors, _ = world_index(when)
                rows.append(sectors.rename(date))
            except (RuntimeError, ValueError):  # the day before it stands in
                skipped.append(f"{when:%B %d}")
        date, sectors, regions = world_index()
        rows.append(sectors.rename(date))
        both = pd.concat([both, pd.DataFrame(rows)]).fillna(0.0)
        both = both[~both.index.duplicated(keep="last")].sort_index()
        both.rename_axis("date").to_csv(path, float_format="%.6f")
        regions.rename_axis("region").rename("weight").to_csv(folder / "regions.csv", float_format="%.6f")
        return f"world index holdings of {date:%B %d, %Y}, {len(rows)} date(s) added" + (
            f", none for {', '.join(skipped)}" if skipped else ""
        )

    attempt("Yahoo Finance", prices)
    for name in SERIES:
        attempt(f"FRED {name}", lambda n=name: series(n))
    attempt("iShares", world)
    if failed:
        raise RuntimeError("some downloads failed:\n  " + "\n  ".join(failed))
