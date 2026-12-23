# Data

Everything here is real. Nothing is filled in by hand without a document and page next to it.

- `calpers/documents.csv`: the CalPERS documents behind every figure in `calpers/`, with their addresses.
- `calpers/policy.csv`: the targets and ranges of CERBT Strategies 1, 2 and 3, with the date each set took effect. The ranges in force from October 2018 to September 2022 are blank, because none of the documents gives them. They are only needed to rebuild past benchmarks, which use the targets.
- `calpers/bond_index.csv`: the weights of the trust's custom bond benchmark, before and after October 1, 2022.
- `calpers/assumptions.csv` and `calpers/correlations.csv`: the board's expected compound returns over 5 and 20 years, volatilities and correlations, from the June 2026 study (second and fourth quarter of 2025).
- `calpers/study_limits.csv` and `calpers/study_mixes.csv`: the limits CalPERS' staff used to look for candidate mixes, and the 11 mixes with the return and volatility CalPERS published for each.
- `calpers/published_returns.csv`: returns CalPERS published for the three strategies, their benchmarks and each asset class's benchmark. Used only to check the index funds.
- `calpers/holdings.csv` and `calpers/size.csv`: what Strategy 1 held on June 30, 2026, and the size of the three strategies on November 30, 2026.
- `ishares/sector_weights.csv`: the world equity market by sector at month ends since October 2011, added up from the holdings of the iShares MSCI ACWI UCITS ETF. December 2011 and January to June 2017 are not in iShares' archive, so the last known weights carry forward.
- `sample/fund_returns.csv.gz`: daily total returns of the 20 funds from June 27, 2008 to December 22, 2026, worked out from Yahoo Finance's adjusted closes. Returns only, no prices.
- `sample/dividends.csv`: each fund's dividends as a share of its price, for the dividend yield and for spotting late ones.
- `sample/rates.csv`: 3-month Treasury bills (DTB3) and 10-year breakeven inflation (T10YIE). `sample/economy.csv`: consumer prices (CPIAUCSL) and potential GDP (GDPPOT). All from FRED.
- `sample/regions.csv`: the world equity market by region on December 21, 2026.
- `cache/` (not in the repository): the raw downloads.

`allocation download` fills `cache/`, and `python scripts/make_sample.py` turns the cache into the sample.
