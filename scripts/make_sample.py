"""Refreshes the offline sample from the cache.

    python scripts/make_sample.py    # after `allocation download`

data/sample keeps daily returns, never prices: Yahoo Finance's price history
is not ours to republish. The sector weights in data/ishares are totals by
sector, added up from the fund's holdings.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from asset_allocation.load import dividends, fund_returns
from asset_allocation.market import ALL

CACHE, DATA = Path("data/cache"), Path("data")


def main() -> None:
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    prices = {t: pd.read_csv(CACHE / "prices" / f"{t}.csv", index_col="Date", parse_dates=True) for t in ALL}
    returns = fund_returns(prices, today)
    folder = DATA / "sample"
    folder.mkdir(exist_ok=True)
    returns.rename_axis("date").to_csv(
        folder / "fund_returns.csv.gz", float_format="%.6f", compression={"method": "gzip", "mtime": 0}
    )

    paid = dividends(prices, returns.index[0], returns.index[-1])
    paid.to_csv(folder / "dividends.csv", index=False, float_format="%.6f")

    def series(name: str) -> pd.Series:
        return pd.read_csv(CACHE / "fred" / f"{name}.csv", index_col=0, parse_dates=True)[name]

    rates = pd.DataFrame({name: series(name) for name in ("DTB3", "T10YIE")})
    rates.loc["2008-06-01" : str(returns.index[-1].date())].dropna(how="all").rename_axis("date").to_csv(
        folder / "rates.csv"
    )
    economy = pd.DataFrame({name: series(name) for name in ("CPIAUCSL", "GDPPOT")})
    economy.loc["2008-01-01":].dropna(how="all").rename_axis("date").to_csv(folder / "economy.csv", float_format="%.3f")
    (DATA / "ishares").mkdir(exist_ok=True)
    (DATA / "ishares" / "sector_weights.csv").write_bytes((CACHE / "ishares" / "sector_weights.csv").read_bytes())
    (folder / "regions.csv").write_bytes((CACHE / "ishares" / "regions.csv").read_bytes())
    print(f"sample to {returns.index[-1]:%B %d, %Y}: {len(returns)} days")


if __name__ == "__main__":
    main()
