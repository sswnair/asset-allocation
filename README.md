# Asset allocation

[![tests](https://github.com/sswnair/asset-allocation/actions/workflows/tests.yml/badge.svg)](https://github.com/sswnair/asset-allocation/actions/workflows/tests.yml)

25 ways to split money between equities, bonds, TIPS, REITs, commodities and cash, each worked out again whenever prices change. The report shows what every approach asks for today, how it has done since 2011 after costs, and lets an investor pick one by return, risk, any performance ratio or the chance of reaching a goal.

The case is real: Strategy 1 of the California Employers' Retiree Benefit Trust (CERBT), $25.8bn on November 30, 2026, managed by CalPERS. Its targets, its limits, its bond benchmark and its board's return assumptions come from CalPERS' own documents. Prices, rates and sector weights are downloaded on every run.

![The weights each approach asks for on December 22, 2026](docs/allocations.svg)

## What it does

- **Strategic allocation.** The trust's three strategies, 60/40 and equal weights. Then the best mix for seven goals (maximum return, minimum risk, maximum Sharpe, Sortino and Treynor ratios, minimum tail loss, equal risk) on the board's 20-year assumptions, kept current as prices use up part of the expected return.
- **Dynamic allocation.** The same seven goals on the last three years of prices, solved again at every month end. A risk ladder that steps down through the trust's strategies when volatility rises, and portfolio insurance with a rising floor.
- **Tactical allocation.** Momentum tilts through the Black-Litterman model, inside the trust's own limits. Trend following on a ten-month average. Sector tilts that move ten global sector funds up to five points from their market weight.
- **The Leader.** Moves every month to whichever rule has the best three-year Sharpe ratio, to see what following the best performer is worth.
- **Rebalancing.** Nine rules on the same targets: never, by the calendar (daily to yearly), at the trust's limits, half of them, or halfway back, and Norway's two-point rule.
- **Measurement.** 38 measures for each approach, Brinson attribution, factor exposures, risk budgets, value at risk, past sell-offs, goals-based planning, and tests of whether a result is skill or luck. `docs/formulas.md` lists every formula by CFA curriculum topic.
- Writes one HTML report with an interactive chooser, a `summary.json` that says how current each source is, and the CSV files behind them. The [latest report](https://sswnair.github.io/code/reports/asset-allocation.html) is online and updates every weekday.

## How to run it

```bash
git clone https://github.com/sswnair/asset-allocation.git
cd asset-allocation
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

allocation download            # prices, rates and sector weights into data/cache/
allocation run                 # today's allocations, output/report.html
allocation run --sample        # offline, on data/sample
```

Run `download` and `run` every day and the allocations follow the market. Prices come from Yahoo Finance through `yfinance`, rates and inflation from FRED, and sector weights from the holdings of an iShares fund. A source that fails keeps its last copy, and the run says so. FRED's graph download sometimes stops answering programs. Its API does not, and a key is free from [fredaccount.stlouisfed.org](https://fredaccount.stlouisfed.org/apikeys). With the key in `FRED_API_KEY`, `download` uses the API.

Only prices to the last finished day are used, so a run while markets are open does not mix in a half-done close. CalPERS' figures change when the board acts. They are typed into `data/calpers/`, each with its document and page.

## What the sample shows

A run on the closes of December 22, 2026. The record runs from July 2011 to November 2026, 185 months, after a trading cost of 0.10% of the value traded.

| Approach | Equities | Bonds | TIPS | REITs | Commod. | Cash | Return a year | Volatility | Worst fall | Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| Policy benchmark (Strategy 1's targets) | 49 | 23 | 5 | 20 | 3 | 0 | 6.9% | 11.2% | 23.7% | 0.50 |
| 60/40 mix | 60 | 40 | 0 | 0 | 0 | 0 | 7.3% | 10.3% | 23.8% | 0.58 |
| Maximum return (long-term) | 84 | 0 | 5 | 8 | 3 | 0 | 8.9% | 13.5% | 24.1% | 0.57 |
| Minimum risk (long-term) | 0 | 72 | 15 | 8 | 5 | 0 | 3.2% | 6.7% | 19.3% | 0.25 |
| Maximum Sharpe (long-term) | 6 | 78 | 5 | 8 | 3 | 0 | 3.7% | 7.2% | 20.8% | 0.31 |
| Maximum return (adaptive) | 82 | 0 | 5 | 8 | 5 | 0 | 7.7% | 12.6% | 24.1% | 0.52 |
| Maximum Sharpe (adaptive) | 82 | 0 | 5 | 8 | 5 | 0 | 3.3% | 8.3% | 21.6% | 0.23 |
| Tactical tilts | 46 | 18 | 3 | 24 | 6 | 2 | 6.7% | 11.0% | 22.3% | 0.49 |
| Trend following | 0 | 0 | 0 | 20 | 0 | 80 | 4.0% | 6.9% | 10.9% | 0.37 |
| Sector tilts | 49 | 23 | 5 | 20 | 3 | 0 | 7.3% | 11.1% | 22.4% | 0.54 |
| Risk ladder | 49 | 23 | 5 | 20 | 3 | 0 | 5.6% | 9.9% | 21.9% | 0.44 |
| Portfolio insurance | 39 | 18 | 4 | 16 | 2 | 21 | 4.6% | 7.8% | 15.9% | 0.39 |
| Leader | 82 | 0 | 5 | 8 | 5 | 0 | 5.0% | 8.8% | 15.3% | 0.41 |

Weights are percentages for today, and the report has all 25. The long-term mixes are built on today's assumptions, so their record is that of today's mix held since 2011. The other rules only use what was known at the time.

**The plain mix is hard to beat.** Of the 13 rules that change their weights and could have been followed at the time, two beat the policy benchmark after costs. Following the best performer did not pay: the Leader earned 5.0% a year against 6.9%.

![Growth of $1](docs/growth.svg)

**Weights move a lot when the inputs are recent prices.** The maximum Sharpe mix on the last three years went from almost no equities to more than 70% and back several times, and earned 3.3% a year. The window matters: over the 160 months that every window covers, it earned 2.9% a year with three years of prices, 4.7% with five, and the plain mix 6.9%.

![What the maximum Sharpe mix held](docs/weights.svg)

**Cutting losses costs return.** Trend following had less than half the benchmark's worst fall (10.9% against 23.7%) and gave up 2.8 points a year for it. On December 22 it was out of everything but REITs.

**Two gains that do not hold up.** The sector tilts beat the benchmark by 0.4 points a year, but the same sector funds at plain market weights beat it by 0.3. The tilting added 0.1 points, which is too small to tell from luck (t-statistic 0.8). The momentum signal behind the tactical tilts had no skill at ranking the asset classes: its information coefficient averaged 0.00.

**Fewer trades did as well.** Trading back to target only when a class left the trust's range took 8 trades in 15 years, against 186 for a trade every month end. It returned 7.1% a year against 6.9%.

![Equities in Strategy 1 under three trading rules](docs/rebalancing.svg)

**The policy sits almost on the frontier.** On the board's assumptions, kept current, Strategy 1 is expected to earn 6.5% a year with a volatility of 12.3%. The best mix with the same volatility adds 0.04 points.

![Efficient frontiers](docs/frontier.svg)

**Checks against CalPERS.** Strategy 1's targets held in the index funds returned 8.02% a year over the ten years to November 30, 2026. CalPERS' published benchmark returned 7.86%. The 11 candidate mixes in CalPERS' 2026 study, rebuilt from its assumptions, come within 0.1 points of the volatility it published for each.

As of that run Yahoo Finance showed no December dividend for VT, RXI and IXP, which had paid by that day in each of the last three years. The report spots this and says so. If the dividends are only late, the part of a portfolio in VT is worth about 0.8% more than shown.

## How the code is organized

```
src/asset_allocation/
  returns.py      return measures and Treasury bill yields
  risk.py         volatility, drawdowns, risk budgets, value at risk, EWMA and GARCH
  ratios.py       Sharpe, Treynor, Sortino, information ratio, capture and the rest
  theory.py       utility, the capital allocation line, the CAPM
  frontier.py     the efficient frontier with limits, solved exactly; tail loss, Sortino, equal risk, resampling
  estimates.py    Ledoit-Wolf, Jorion, Black-Litterman, reverse optimization, Grinold-Kroner, Singer-Terhaar
  active.py       value added, active share, the fundamental law
  attribution.py  Brinson models and Carino linking
  factors.py      factor regressions and style analysis
  goals.py        required returns, shortfall, Monte Carlo wealth
  luck.py         Newey-West, bootstrap and deflated Sharpe tests
  policy.py       the trust's targets, limits, bond benchmark and assumptions
  market.py       the funds, the asset classes and Treasury bills
  inputs.py       what was known on a day: every rule decides from this
  strategic.py    long-term and adaptive mixes for each goal
  tactical.py     momentum tilts and trend following
  sectors.py      sector tilts
  dynamic.py      the risk ladder and portfolio insurance
  rebalance.py    calendar and range rules
  leader.py       following the best performer
  engine.py       the daily simulation, with trades at the next close
  measures.py     every measure for one approach
  pipeline.py     one run, from data to results
  analysis.py     the questions the report answers
  sources.py      downloads from Yahoo Finance, FRED and iShares
  load.py         downloads or sample into one dataset, late dividends
  sections.py     what each section of the report says
  chooser.py      the interactive chooser and the frontier slider
  charts.py       the charts, as inline SVG
  text.py         number formats and wording
  report.py       puts the page, the CSV files and summary.json together
  web/            the page's style sheet and scripts
  cli.py          the command line
data/calpers/     CalPERS' figures with document and page
data/ishares/     the world equity market by sector, month by month
data/sample/      returns, rates and dividends for --sample and the tests
docs/formulas.md  every formula by CFA curriculum topic
scripts/          the README figures and the offline sample
```

The finance is in pure functions with no file or network access.

## Sources

- CalPERS, [CERBT Fund investment policy](https://www.calpers.ca.gov/documents/policy-cerbt-fund/download), effective October 1, 2022, and [the policy before it](https://www.calpers.ca.gov/sites/default/files/spf/docs/board-agendas/201602/invest/item09b-01.pdf), February 2016
- CalPERS, Asset Liability Management for the affiliate funds: [June 2026](https://www.calpers.ca.gov/documents/202606-invest-agenda-item05b-01-a/download) and [March 2022](https://www.calpers.ca.gov/documents/202203-invest-item07b-01-a/download)
- CalPERS, CERBT fact sheets, November 30, 2026: [Strategy 1](https://www.calpers.ca.gov/documents/cerbt-strategy-1/download), [Strategy 2](https://www.calpers.ca.gov/documents/cerbt-strategy-2/download), [Strategy 3](https://www.calpers.ca.gov/documents/cerbt-strategy-3/download)
- CalPERS, [Affiliates Performance and Risk](https://www.calpers.ca.gov/documents/202609-invest-agenda-item05c-01-a/download), June 30, 2026
- Yahoo Finance, daily prices and dividends: [VT](https://finance.yahoo.com/quote/VT/), [TLT](https://finance.yahoo.com/quote/TLT/), [MBB](https://finance.yahoo.com/quote/MBB/), [LQD](https://finance.yahoo.com/quote/LQD/), [HYG](https://finance.yahoo.com/quote/HYG/), [EMB](https://finance.yahoo.com/quote/EMB/), [TIP](https://finance.yahoo.com/quote/TIP/), [RWO](https://finance.yahoo.com/quote/RWO/), [GSG](https://finance.yahoo.com/quote/GSG/), [BIL](https://finance.yahoo.com/quote/BIL/), and the sector funds [IXN](https://finance.yahoo.com/quote/IXN/), [IXG](https://finance.yahoo.com/quote/IXG/), [IXJ](https://finance.yahoo.com/quote/IXJ/), [EXI](https://finance.yahoo.com/quote/EXI/), [RXI](https://finance.yahoo.com/quote/RXI/), [IXP](https://finance.yahoo.com/quote/IXP/), [KXI](https://finance.yahoo.com/quote/KXI/), [IXC](https://finance.yahoo.com/quote/IXC/), [MXI](https://finance.yahoo.com/quote/MXI/), [JXI](https://finance.yahoo.com/quote/JXI/)
- FRED, Federal Reserve Bank of St. Louis: [DTB3](https://fred.stlouisfed.org/series/DTB3), [CPIAUCSL](https://fred.stlouisfed.org/series/CPIAUCSL), [T10YIE](https://fred.stlouisfed.org/series/T10YIE), [GDPPOT](https://fred.stlouisfed.org/series/GDPPOT)
- iShares, [MSCI ACWI UCITS ETF](https://www.ishares.com/ch/individual/en/products/251850/ishares-msci-acwi-ucits-etf), holdings by company
- Norwegian Ministry of Finance, [management mandate for the Government Pension Fund Global](https://www.regjeringen.no/contentassets/9d68c55c272c41e99f0bf45d24397d8c/gpfg_mandate_updated_translation.pdf), September 4, 2026, for the two-point rebalancing rule
- The papers behind each method are named in `docs/formulas.md`.

The repository keeps daily returns, never Yahoo Finance's prices, and sector totals, never the fund's list of holdings.

## What it leaves out

- Private assets, active funds, leverage, short positions and derivatives.
- The liabilities behind the trust. Each employer has its own, so there is no surplus to optimize.
- Taxes, currency hedging, and trading costs that jump in a crisis. Returns are in US dollars.
- A longer history. The funds go back to June 2008 and three years are needed to start, so the record has one long rise in equities, one jump in rates and one pandemic. Results over 15 years do not settle which rule is best.
- Advice. This is a research project, and its figures are not a recommendation to buy anything. CFA Institute does not endorse it.

## Tests

```bash
pytest
```

165 tests, offline, in about 15 seconds. Every formula has a test worked out by hand, with the arithmetic in a comment. The optimizer is compared with a numerical search. One test scrambles every return after a day and checks that no value, weight or estimate before it moves. Others check that weights stay inside their limits on every day, that attribution adds up to the active return, that the index funds track the published benchmarks, that a real iShares feed is read correctly and a broken one refused, and that the sample reproduces the numbers above.

---

Sanjay Nair, CFA · [sswnair.github.io](https://sswnair.github.io)
