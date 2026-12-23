# Formulas

Every formula in the project, by CFA Program curriculum topic, with the function that computes it and the place it appears in the report. The level and topic are where the curriculum teaches the formula. Those from research papers name the paper. CFA Institute does not endorse this project.

Worked examples use the run of December 22, 2026. Each function also has a test worked out by hand, with the arithmetic in a comment.

## Conventions

- Returns and weights are decimals in the code: 0.05 is 5%.
- The record is monthly returns after costs, from July 2011. A yearly figure is the monthly mean times 12, or the monthly standard deviation times the square root of 12. "Return a year" is compounded.
- Standard deviations use n - 1.
- Losses are positive: a value at risk of 0.045 is a 4.5% loss.
- The risk-free rate is the 3-month Treasury bill, for the days in each month.
- The benchmark is Strategy 1's targets in the index funds, reset at every month end with no cost.
- `w` is a vector of weights, `C` a covariance matrix, `mu` expected returns and `rf` the risk-free rate.

## 1. Returns (`returns.py`)

Level I, Quantitative Methods.

| Measure | Formula | Function | In the report |
|---|---|---|---|
| Holding period return | (end - begin + income) / begin | `holding_period_return` | The record |
| Price and income return | (end - begin) / begin, and income / begin | `price_and_income_return` | The record, world equities |
| Arithmetic mean | sum of r / n | `arithmetic_mean` | Every measure |
| Geometric mean | [(1 + r1)...(1 + rn)]^(1/n) - 1 | `geometric_mean` | The record, capture ratios |
| Harmonic mean | n / (1/x1 + ... + 1/xn) | `harmonic_mean` | Planning for a goal, a saver's average cost |
| Annualized return | (1 + total)^(1 / years) - 1 | `annualize` | Every return a year |
| Continuously compounded | ln(1 + r) | `continuously_compounded` | The record |
| Real return | (1 + r) / (1 + inflation) - 1 | `real_return` | Every measure |
| Time-weighted return | product of V(t+1) / (V(t) + flow(t)), less 1 | `time_weighted_return` | Planning for a goal, savers |
| Money-weighted return | the rate that makes the flows' present value zero | `money_weighted_return` | Planning for a goal, savers |
| Leveraged return | r + (debt / equity) x (r - borrowing rate) | `leveraged_return` | Not used: the trust's targets add up to 100% |
| After-tax return and volatility | r x (1 - t), sigma x (1 - t) (Level III) | `after_tax_return`, `after_tax_volatility` | Not used: the trust pays no tax |

Example: Strategy 1 turned $1 into $2.7948 over 185 months. 2.7948^(12 / 185) - 1 = 6.89% a year. Inflation averaged 2.68%, so the real return is 1.0689 / 1.0268 - 1 = 4.10%.

### Treasury bill yields

Level I, Fixed Income. Bills are quoted on a bank discount basis: a share of face value on a 360-day year.

```
price                    P   = 1 - discount x days / 360
holding period yield     HPY = (1 - P) / P
money market yield             HPY x 360 / days
bond equivalent yield          HPY x 365 / days
effective annual yield         (1 + HPY)^(365 / days) - 1
```

Example: 4.34% for 91 days. P = 1 - 0.0434 x 91 / 360 = 0.98903, HPY = 1.109%, so 4.39%, 4.45% and 4.52%. The report shows all of them under Strategic allocation, and the effective yield is the cash return every optimizer uses (`tbill_return` turns it into a return for the days held).

## 2. Risk of one series (`risk.py`)

| Measure | Formula | Function | Level and topic |
|---|---|---|---|
| Volatility | standard deviation x sqrt(periods) | `volatility` | I, Quantitative Methods |
| Mean absolute deviation | average of abs(r - mean) | `mean_absolute_deviation` | I, Quantitative Methods |
| Downside deviation | sqrt(sum of min(r - target, 0)^2 / n) | `downside_deviation` | I, Quantitative Methods |
| Coefficient of variation | standard deviation / mean | `coefficient_of_variation` | I, Quantitative Methods |
| Skewness | average of (r - mean)^3 / s^3 | `skewness` | I, Quantitative Methods |
| Excess kurtosis | average of (r - mean)^4 / s^4, less 3 | `excess_kurtosis` | I, Quantitative Methods |
| Covariance, correlation | sum of (x - mean)(y - mean) / (n - 1); over the two deviations | `covariance`, `correlation` | I, Quantitative Methods |
| Beta | covariance with the market / market variance | `beta` | I, Portfolio Management |
| Drawdown | value / highest value so far - 1 | `drawdowns`, `max_drawdown`, `longest_drawdown` | III, Performance Measurement |

All are in the table "Every measure", for every approach.

## 3. Performance ratios (`ratios.py`)

`e` is the return less the bill rate, `a` the return less the benchmark's.

| Ratio | Formula | Function | Level and topic |
|---|---|---|---|
| Sharpe | mean(e) / sd(e) | `sharpe_ratio` | I, Portfolio Management |
| M-squared (M2) | Sharpe x benchmark volatility + rf | `m_squared` | I, Portfolio Management |
| M2 alpha | M2 - benchmark return | `m_squared_alpha` | I, Portfolio Management |
| Treynor | mean(e) / beta | `treynor_ratio` | I, Portfolio Management |
| Jensen's alpha | mean(e) - beta x mean(benchmark's e) | `jensen_alpha` | I, Portfolio Management |
| Appraisal | Jensen's alpha / residual risk | `appraisal_ratio`, `residual_risk` | III, Performance Measurement |
| Sortino | mean(e) / downside deviation | `sortino_ratio` | III, Performance Measurement |
| Roy's safety-first | (mean - lowest acceptable return) / volatility | `roy_safety_first` | I, Quantitative Methods |
| Shortfall probability | N(-safety-first ratio) | `shortfall_probability` | I, Quantitative Methods |
| MAR and Calmar | return a year / largest drawdown; Calmar uses the last 3 years | `mar_ratio`, `calmar_ratio` | I, Alternative Investments |
| Gain to loss | average gain / average loss | `gain_to_loss` | |
| Active return | mean(a) | `active_return` | II, Portfolio Management |
| Tracking error | sd(a) | `tracking_error` | II, Portfolio Management |
| Information ratio | mean(a) / sd(a) | `information_ratio` | II, Portfolio Management |
| Batting average | share of months ahead of the benchmark | `batting_average` | |
| Up and down capture | geometric mean return in the benchmark's up (down) months / the benchmark's | `upside_capture`, `downside_capture` | III, Performance Measurement |
| Capture ratio | upside capture / downside capture | `capture_ratio` | III, Performance Measurement |

The lowest acceptable return is the 6.57% a year CalPERS' study expects of Strategy 1.

Example: the benchmark earned an average of 5.596% a year over bills, with a deviation of 11.211%. Sharpe = 5.596 / 11.211 = 0.50. Sector tilts have a Sharpe ratio of 0.5414, so M2 = 0.5414 x 11.211% + 1.683% = 7.75%.

## 4. Portfolio theory (`theory.py`, `risk.py`)

| Idea | Formula | Function | In the report |
|---|---|---|---|
| Portfolio return | sum of w x mu | `portfolio_return` | Expected returns everywhere |
| Portfolio volatility | sqrt(w' C w) | `portfolio_volatility` | Expected volatility everywhere |
| Diversification ratio | portfolio volatility / weighted average volatility | `diversification_ratio` | Risk, and a ranking in the chooser |
| Effective number of positions | 1 / sum of w^2 | `effective_assets` | Risk, and a ranking in the chooser |
| Utility | E(R) - 0.5 x A x variance | `utility` | By risk aversion, and a ranking in the chooser |
| Share in the risky portfolio | (E(R) - rf) / (A x variance) | `risky_share` | By risk aversion, last column |
| Capital allocation line | rf + (E(R) - rf) / sigma x target volatility | `capital_allocation_line` | Pick a level of risk |
| CAPM, security market line | rf + beta x (E(market) - rf) | `capm` | Risk, the return each class's beta asks for |
| Systematic share of risk | beta^2 x market variance / total variance | `systematic_share` | Every measure |
| Geometric from arithmetic mean | mean - variance / 2 | `geometric_from_arithmetic` | Every expected compound return |

Level I, Portfolio Management. The last row is Level III, Asset Allocation, and the effective number is Level III, Portfolio Construction.

## 5. Finding the best mix (`frontier.py`)

Level III, Asset Allocation (mean-variance optimization).

With limits on every asset, each asset at the best mix sits at its lower limit, at its upper limit or in between. With five assets that is 3^5 = 243 patterns, and within each one the answer has a closed form:

```
w(k) = a + k b        k = 1 / risk aversion
```

`a` is the pattern's minimum variance mix and `b` the direction that adds return most cheaply. The code works out every pattern and keeps the best mix that fits the limits, so there is no search that could stop early.

| Goal | What it maximizes | Function |
|---|---|---|
| Maximum return | E(R) | `Frontier.highest_return` |
| Minimum risk | lowest w' C w | `Frontier.lowest_risk` |
| Maximum Sharpe | (E(R) - rf) / sigma; inside a pattern at k = var(a) / (E(a) - rf) | `Frontier.best_sharpe` |
| Maximum Treynor | (E(R) - rf) / beta to Strategy 1; always at a corner | `Frontier.best_treynor` |
| Maximum Sortino | mean over bills / downside deviation, on monthly scenarios | `best_sortino` |
| Minimum tail loss | lowest average loss in the worst 5% of months, a linear program (Rockafellar and Uryasev, 2000) | `lowest_cvar` |
| Equal risk | the same w x (C w) for every asset (risk parity) | `risk_parity` |
| Best utility, a given return, a given risk | as named | `best_utility`, `for_return`, `for_risk` |
| Resampled | the average of the maximum Sharpe mixes from 500 simulated sets of inputs (Michaud, 1998) | `resampled` |

`Frontier.curve` gives the 60 mixes behind the report's slider.

## 6. Inputs: covariance and expected returns (`estimates.py`)

Level III, Capital Market Expectations and Asset Allocation.

**Shrinkage of the covariance matrix** (Ledoit and Wolf, 2004). `C = d x target + (1 - d) x sample`, where the target keeps the variances and sets every correlation to the average. The data choose `d`: 4.3% on December 22.

**Shrinkage of the average returns** (Jorion, 1986). Each average moves toward the return of the minimum variance mix by `d = (n + 2) / [(n + 2) + T (m - m0)' C^-1 (m - m0)]`. On December 22, `d` is 65%: three years of returns say little about the next one.

**Keeping the board's assumptions current** (`remaining_return`). If a class was expected to earn `r` a year for `H` years, and $1 has already become `g` after `t` years, what is left is

```
[(1 + r)^H / g]^(1 / (H - t)) - 1
```

Example: commodities were expected to earn 4.6% a year for 20 years and have returned 41.2% in the first 0.975. (1.046^20 / 1.412)^(1 / 19.025) - 1 = 2.96% a year.

**Reverse optimization** (`implied_returns`). `rf + A C w`: the returns that make the weights the best choice. With the trust's mix as the market portfolio, these are also the CAPM's returns.

**Black-Litterman** (`black_litterman`). Implied returns `pi` and views `Q` on the picks `P`, with uncertainty `O`:

```
[(tau C)^-1 + P' O^-1 P]^-1 [(tau C)^-1 pi + P' O^-1 Q]
```

**Grinold-Kroner** (`grinold_kroner`). Dividend yield - change in shares + inflation + real earnings growth + change in P/E. The report uses 1.63% + 2.16% + 1.93% = 5.7%, with no change in shares or P/E.

**Singer-Terhaar** (`singer_terhaar`). Risk premium = integration x correlation x sigma x S + (1 - integration) x sigma x S, where S is the Sharpe ratio of the global market. The report uses 80% integration.

## 7. Tactical, dynamic and sector rules (`tactical.py`, `dynamic.py`, `sectors.py`)

**Momentum score.** The return over the last twelve months less the latest one, over volatility, then standardized across assets and capped at 2 either way.

**Tilts.** View = implied return + 0.10 x volatility x score (Grinold, 1994; `forecast_return`, Level II). The views go through Black-Litterman, and the mix with the best utility for a risk aversion of 2.5 is chosen inside the trust's limits.

**Trend.** Hold a class at its policy weight when its value is above the average of the last ten month ends, and Treasury bills otherwise (Faber, 2007).

**Risk ladder.** Expected volatility comes from an exponentially weighted covariance matrix, `S(t) = 0.97 S(t-1) + 0.03 r r'`. The ladder runs from Strategy 1 through Strategies 2 and 3 to bills, and stands at the highest step whose expected volatility is within 12.42%.

**Portfolio insurance** (constant proportion; Black and Jones, 1987). Share in Strategy 1 = 5 x (value - floor) / value, at most 100%, with a floor of 80% of the highest value so far. Example: 10% below the high, 5 x (0.90 - 0.80) / 0.90 = 55.6%.

**Sector tilts.** Market weight + 5 points x score / 2, never below zero or more than 5 points away. What the caps and floors leave over is spread evenly.

**The Leader.** Each month end, the rule with the best Sharpe ratio over the last 756 trading days, after costs.

## 8. Rebalancing (`rebalance.py`)

Level III, Asset Allocation. Calendar rules trade on fixed dates, and range rules when a class is outside its range (the trust's own range, half of it, or only halfway back). Norway's rule is the one in the mandate of its Government Pension Fund Global: back to target when equities are more than two points away on the last trading day of a month.

**A range that pays for itself** (`corridor`). Drifting by `d` costs 0.5 x A x d^2 x v, where `v` is the variance of the class against the rest of the portfolio. Trading back costs c x d on each side. The two meet at

```
d = 4 c / (A v)        v = s^2 + s_rest^2 - 2 rho s s_rest
```

The formula is this project's own. It has the properties the curriculum lists: wider with a higher trading cost, a higher risk tolerance or a higher correlation with the rest, narrower with a higher volatility.

## 9. Active management (`active.py`)

Level II, Portfolio Management.

| Idea | Formula | Function | In the report |
|---|---|---|---|
| Value added | sum of (w - W) x R | `value_added` | Tactical, last month |
| Active share | half the sum of abs(w - W) (Cremers and Petajisto, 2009) | `active_share` | Tactical |
| Information coefficient | correlation of forecasts and outcomes | `information_coefficient` | Tactical |
| Transfer coefficient | correlation of (active weight x sigma) and (forecast / sigma) | `transfer_coefficient` | Tactical |
| Fundamental law | IR = TC x IC x sqrt(breadth) | `fundamental_law` | Tactical, with a breadth of 5 classes x 12 months |
| Best Sharpe ratio with active risk | sqrt(benchmark Sharpe^2 + IR^2) | `combined_sharpe` | Skill or luck |
| Best amount of active risk | IR / benchmark Sharpe x benchmark volatility | `optimal_active_risk` | Skill or luck |

Example: Sector tilts have an information ratio of 0.49 and the benchmark a Sharpe ratio of 0.50. sqrt(0.499^2 + 0.491^2) = 0.70, at a tracking error of 0.491 / 0.499 x 11.2% = 11.0%.

## 10. Attribution (`attribution.py`)

Level III, Performance Measurement. `w`, `R` are the portfolio's weight and return in a class, `W`, `B` the benchmark's.

```
Brinson, Hood and Beebower    allocation = (w - W) x B
Brinson and Fachler           allocation = (w - W) x (B - total benchmark return)
both                          selection = W x (R - B)     interaction = (w - W) x (R - B)
```

Effects are worked out every day. Cariño's factors (1999) link them so that they add up to the active return over the whole record: day `t` is scaled by `k(t) / K`, with `k = [ln(1 + R) - ln(1 + B)] / (R - B)` for the day and `K` the same for the whole period. The report adds interaction to selection and shows trading costs on their own.

## 11. Factors and style (`factors.py`)

Level II, Portfolio Management (multifactor models), and Level III, Performance Measurement (style).

- **Factor regression** (`factor_risk`). Return over bills = alpha + sum of beta x factor + residual. Variance explained by the factors = b' F b, and the rest is specific. On active returns the two are active factor risk and active specific risk.
- **Macro factor model** (`macro_surprise_return`). R = E(R) + b1 F1 + ... + bk Fk + e, with each F a surprise. The report runs the last finished month through it.
- **Return-based style analysis** (`style_weights`; Sharpe, 1992). The long-only mix of the asset classes whose returns stay closest to the portfolio's.

## 12. Risk budgets and value at risk (`risk.py`)

Level III, Asset Allocation (risk budgets), and Level II, Portfolio Management (value at risk). `z` is 1.645 at 95% and 2.326 at 99%.

| Measure | Formula | Function |
|---|---|---|
| Marginal contribution (MCTR) | (C w) / portfolio volatility | `marginal_contribution` |
| Absolute contribution (ACTR) | w x MCTR; they add up to the portfolio's volatility | `risk_contribution` |
| Excess return to MCTR | (mu - rf) / MCTR; equal for every asset at the best mix | `excess_return_to_mctr` |
| Parametric value at risk | z x sigma - mean | `parametric_var` |
| Historical value at risk | the 5th percentile of past returns, sign changed | `historical_var` |
| Monte Carlo value at risk | the percentile of 200,000 normal draws | `monte_carlo_var` |
| Expected shortfall | the average loss beyond the value at risk; for a normal distribution sigma x density(z) / (1 - confidence) - mean | `parametric_cvar`, `historical_cvar` |
| Marginal and component value at risk | z x MCTR; w x marginal | `marginal_var`, `component_var` |
| Incremental value at risk | value at risk after a trade less before | `incremental_var` |
| Relative value at risk | z x expected tracking error | `relative_var` |

The report also counts how often the 95% figure was exceeded, and runs today's weights through the six deepest falls of world equities since 2008.

## 13. Volatility that moves (`risk.py`)

Level III, Capital Market Expectations.

```
exponentially weighted   v(t) = decay x v(t-1) + (1 - decay) x r(t)^2
GARCH(1,1)               v(t+1) = omega + alpha x r(t)^2 + beta x v(t)
```

`garch_fit` finds alpha and beta by maximum likelihood with the long-run variance set to the sample's. `garch_forecast` averages the path back to the long-run level, at the rate alpha + beta a day.

## 14. Goals (`goals.py`)

| Idea | Formula | Function | In the report |
|---|---|---|---|
| Required return | (goal / start)^(1 / years) - 1 | `required_return` | Doubling your money |
| Lowest likely return | E(R) - z x sigma / sqrt(years) | `lowest_likely_return` | The table by horizon and certainty |
| Chance of a return | normal distribution of log returns | `chance_of_return` | Doubling your money |
| Monte Carlo wealth | 5,000 paths of 12-month blocks of real months | `simulate_wealth` | What $1 may be worth |
| 120 less your age | in equities | `age_rule` | By risk aversion |

Level I, Quantitative Methods, for the first, and Level III, Asset Allocation, for the others. The chooser's "Chance of reaching a goal" simulates 8,000 paths of yearly lognormal returns in the browser, with money added or taken out each year. It ranks the strategic mixes only, since the other rules change their weights along the way.

## 15. Skill or luck (`luck.py`)

- **Regression** (`regress`). Ordinary least squares with Newey-West (1987) errors, Level II, Quantitative Methods. `mean_t_stat` tests an average the same way.
- **Probabilistic and deflated Sharpe ratio** (`probabilistic_sharpe`, `deflated_sharpe`; Bailey and Lopez de Prado, 2012 and 2014). The chance that the true ratio is above a hurdle: `N[(S - hurdle) sqrt(n - 1) / sqrt(1 - skew S + (kurtosis - 1) S^2 / 4)]`. The hurdle is the best ratio that luck alone would show after this many tries.
- **Bootstrap of the gap between two Sharpe ratios** (`sharpe_difference`, in the spirit of Ledoit and Wolf, 2008). Months are drawn in blocks of six, the same for both, 2,000 times.

## 16. How the simulation works (`engine.py`)

- A rule sees closes up to day `t`. The trade happens at the close of day `t + 1`.
- Turnover is the value bought plus sold. Each trade costs 0.10% of it. "Turnover a year" in the tables counts purchases only, the way funds report it.
- Between trades, weights drift with prices.
- Bond weights inside the bond class go back to the benchmark's mix whenever the portfolio trades.

## What is left out

The curriculum teaches more than an allocator that holds index funds can use on real data. Left out on purpose:

- **Derivatives, currency hedging and swaps.** The portfolio holds none.
- **Duration, convexity, spread and yield curve measures.** They need each bond fund's holdings through time, which are not free as a history.
- **Liability-relative allocation** (surplus optimization, immunization). Each employer in the trust has its own liabilities.
- **The Taylor rule, cap rates and other forecasts by asset class.** The board publishes its own expectations, and the project checks equities with Grinold-Kroner and Singer-Terhaar.
- **Private asset measures** (IRR, multiples, public market equivalents). The trust holds no private assets.
- **Measures of trading costs** (implementation shortfall, VWAP). They need real orders, and this project places none.
- **Personal planning** (human capital, life insurance, estate taxes). The investor here is a trust.
- **Company-level valuation and security selection.** Everything here is an index fund.
