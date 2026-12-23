"""Reads the cached downloads, or the offline sample, into a Dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import policy as rules
from .market import ALL, EQUITY_FUND, Market
from .pipeline import Dataset


def fund_returns(prices: dict[str, pd.DataFrame], before: pd.Timestamp) -> pd.DataFrame:
    """Daily total returns from adjusted closes, from the first day every fund
    has one to the last close before `before`. A day missing for one fund
    and not the others stops the run."""
    adjusted = pd.DataFrame({t: prices[t]["Adj Close"] for t in ALL}).sort_index()
    adjusted = adjusted[adjusted.index < before]
    start = max(adjusted[c].first_valid_index() for c in adjusted)
    end = min(adjusted[c].last_valid_index() for c in adjusted)
    adjusted = adjusted.loc[start:end]
    if adjusted.isna().any().any():
        gaps = adjusted.isna().any(axis=1)
        raise ValueError(
            f"prices are missing on {gaps[gaps].index[0]:%B %d, %Y} for"
            f" {', '.join(adjusted.columns[adjusted.isna().any()])}"
        )
    returns = adjusted.pct_change().iloc[1:]
    odd = (returns.abs() > 0.35).any()
    if odd.any():
        raise ValueError(f"a one-day move of more than 35% in {', '.join(odd[odd].index)}: check the prices")
    return returns


def dividends(prices: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Every dividend between two dates, as the income part of that day's
    return: (1 + total return) / (1 + price return) - 1. One row per fund and
    date."""
    rows = []
    for fund in ALL:
        frame = prices[fund].loc[:end]
        income = frame["Adj Close"].pct_change().add(1.0).div(frame["Close"].pct_change().add(1.0)).sub(1.0)
        paid = income[(income > 5e-5) & (income.index >= start)]
        rows.append(pd.DataFrame({"fund": fund, "date": paid.index, "income": paid.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def late_dividends(paid: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """Dividends that look overdue. Yahoo sometimes posts one days after the
    price has dropped for it, and until then the fund's return is too low.

    A fund is late when it paid in this calendar month in each of the last
    three years, the latest of those days has passed by two days or more,
    and it has not paid this month. The usual size is the average of the
    three."""
    out = []
    for fund, rows in paid.groupby("fund"):
        same = rows[rows["date"].dt.month == last.month]
        if (same["date"].dt.year == last.year).any():
            continue
        past = same[same["date"].dt.year >= last.year - 3]
        if past["date"].dt.year.nunique() == 3:
            due = last.replace(day=min(int(past["date"].dt.day.max()), last.days_in_month))
            if last >= due + pd.Timedelta(days=2):
                out.append({"fund": fund, "due": due, "income": float(past["income"].mean())})
    return pd.DataFrame(out, columns=["fund", "due", "income"])


def dividend_yield(returns: pd.Series, paid: pd.DataFrame, fund: str) -> float:
    """The fund's last four dividends over its latest price."""
    income = paid[paid["fund"] == fund].set_index("date")["income"]
    income = income[income.index.isin(returns.index)]
    price = ((1.0 + returns) / (1.0 + income.reindex(returns.index).fillna(0.0))).cumprod()
    last = income.iloc[-4:]
    return float((last * price.shift(1)[last.index]).sum() / price.iloc[-1])


def _csv(path: Path, value: str) -> pd.Series:
    return pd.read_csv(path, index_col=0, parse_dates=True)[value]


def dataset(data: Path, cache: Path | None = None, today: pd.Timestamp | None = None) -> tuple[Dataset, dict]:
    """The Dataset for a run, and the dates and side figures the report
    quotes. Without a cache folder the sample in data/sample is used."""
    today = today or pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    if cache is None:
        folder = data / "sample"
        funds = pd.read_csv(folder / "fund_returns.csv.gz", index_col="date", parse_dates=True)
        rates = pd.read_csv(folder / "rates.csv", index_col="date", parse_dates=True)
        bills, breakeven = rates["DTB3"].dropna(), rates["T10YIE"].dropna()
        slow = pd.read_csv(folder / "economy.csv", index_col="date", parse_dates=True)
        prices, potential = slow["CPIAUCSL"].dropna(), slow["GDPPOT"].dropna()
        sectors = pd.read_csv(data / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True)
        regions = pd.read_csv(folder / "regions.csv", index_col="region")["weight"]
        paid = pd.read_csv(folder / "dividends.csv", parse_dates=["date"])
    else:
        needed = (
            [cache / "prices" / f"{t}.csv" for t in ALL]
            + [cache / "fred" / f"{s}.csv" for s in ("DTB3", "CPIAUCSL", "T10YIE", "GDPPOT")]
        )
        missing = [p.name for p in needed if not p.exists()]
        if missing:
            raise SystemExit(f"{', '.join(missing)} not in {cache}: run `allocation download` first, or use --sample")
        histories = {t: pd.read_csv(cache / "prices" / f"{t}.csv", index_col="Date", parse_dates=True) for t in ALL}
        funds = fund_returns(histories, today)
        paid = dividends(histories, funds.index[0], funds.index[-1])
        bills, breakeven = _csv(cache / "fred" / "DTB3.csv", "DTB3"), _csv(cache / "fred" / "T10YIE.csv", "T10YIE")
        prices, potential = _csv(cache / "fred" / "CPIAUCSL.csv", "CPIAUCSL"), _csv(
            cache / "fred" / "GDPPOT.csv", "GDPPOT"
        )
        newer = cache / "ishares" / "sector_weights.csv"
        sectors = pd.read_csv(
            newer if newer.exists() else data / "ishares" / "sector_weights.csv", index_col="date", parse_dates=True
        )
        path = cache / "ishares" / "regions.csv"
        regions = pd.read_csv(path if path.exists() else data / "sample" / "regions.csv", index_col="region")["weight"]
    last = funds.index[-1]
    bills = bills[bills.index <= last] / 100.0
    monthly = pd.Series(prices.to_numpy(dtype=float), index=pd.PeriodIndex(prices.index, freq="M"))
    mixes = rules.study_mixes(data)
    built = Dataset(
        market=Market(funds, bills.reindex(bills.index.union(funds.index)).ffill(), rules.bond_mix(data, last)),
        policies=rules.policies(data, last),
        board=rules.assumptions(data),
        limits=rules.study_limits(data),
        sectors=sectors[sectors.index <= last],
        prices=monthly,
        required=float(mixes.loc["Strategy 1", "net_return"]),
        board_risk=float(mixes.loc["Strategy 1", "volatility"]),
    )
    decade = potential.index[potential.index <= last][-1]
    later = potential[potential.index <= decade + pd.DateOffset(years=10)]
    side = {
        "prices": last,
        "bills": bills.index[-1],
        "consumer_prices": monthly.index[-1],
        "sectors": built.sectors.index[-1],
        "dividend_yield": dividend_yield(funds[EQUITY_FUND], paid, EQUITY_FUND),
        "dividends": paid,
        "late": late_dividends(paid, last),
        "breakeven": float(breakeven[breakeven.index <= last].iloc[-1]) / 100.0,
        "real_growth": float((later.iloc[-1] / potential[decade]) ** (365.25 / (later.index[-1] - decade).days) - 1),
        "regions": regions,
    }
    return built, side
