# Realistic Backtesting Engine

[![tests](https://github.com/thirdbrew/Back-Testing-Engine/actions/workflows/tests.yml/badge.svg)](https://github.com/thirdbrew/Back-Testing-Engine/actions/workflows/tests.yml)

**Question:** Will a naive EMA(5/8) crossover strategy survive realistic trading costs? To find out, I built this backtester and tested it on 5 years of daily stock prices for AAPL.

**Short answer:** No. After costs the return is +6.7% over 5 years compared to +134% for buying and holding. Worse drawdown. Its mean daily return is statistically indistinguishable from zero. The repository is the evidence.

> [!NOTE]
> **Correction.** I originally published a walk-forward out-of-sample return of
> +60.2%. This was incorrect. The stitched curve had different equity levels at
> the folds, so it invented return at the seams. The correct figure is +50.0%.
> This makes the strategy look *worse*, not better. The notebook has been re-run
> and now reports the corrected number.

I'm not trying to find a profitable strategy. I'm trying to build a backtester that I can trust to tell me the truth, and then show you a worked example of it telling me bad news cleanly.

## Method

A signal is a target position, as a fraction of equity in `[-1, 1]`, determined at the close of each bar. The engine is an explicit bar-by-bar loop, and a decision made at the close of one bar can only be filled at the open of the next bar. There is exactly one place in the code where a decision becomes a fill, and it is structurally incapable of looking into the future. A test scrambles all prices after a chosen bar and asserts that the positions up to that bar don't move ([`tests/test_lookahead.py`](tests/test_lookahead.py)).

Every fill pays frictions (half spread, slippage and commission) against the trader. These are all in basis points and configurable. We use an average cost basis for accounting. Cash is the single source of truth. We do a reconciliation check (`reconcile_pnl` in [`backtester/metrics.py`](backtester/metrics.py)) to rebuild equity two independent ways: once using the cash ledger plus the marked position, and once using the realized trade PnL plus the mark on whatever is still open. The tests check that both residuals are zero.

The engine only trades when the target fraction changes. It doesn't rebalance back to the target every bar. So trade count and turnover reflect the real activity of the signal, not accounting noise.

## Assumptions (and their limits)

- **One asset, one regime.** Daily AAPL 2013-02-08 to 2018-02-07 (1,259 bars). A long-biased strategy will look good here for reasons other than skill.
- **Costs.** Half spread 1.0 bps, slippage 0.5 bps, commission 0.5 bps by default. Liquid large-cap equity assumptions.
- **Sharpe.** rf = 0. Daily returns annualized by √252. Sample standard deviation (ddof=1).
- **Fills.** Fills happen at bar open. No volume or market impact model. Dividends ignored (price return only). No borrow cost on shorts.
- **Results.** Everything in-sample on a single series, except the walk-forward test below. Treat all numbers as illustrative of method, not estimates of edge.

## The honest conclusion

AAPL daily, 2013-02-08 to 2018-02-07, after costs:

| | EMA(5/8) long/short | Buy & hold |
|---|---:|---:|
| Total return | +6.7% | +134.3% |
| Sharpe | 0.17 | 0.85 |
| Max drawdown | −43% | −32% |
| Trades | 118 | 1 |
| Win rate | 30.5% | n/a |
| Annualized turnover | 46.6× | 0 |

The mean daily return after costs has a t-stat of 0.38, so we can't reject that it's zero. Sweeping the EMA lengths over a 6×6 grid gives after-cost Sharpes from −0.48 to +0.71. They flip sign between neighboring settings. This is the classic fingerprint of noise, not signal. A walk-forward test, where we tune the parameters on each training block and then trade them on the next unseen block, always lands on the same corner of the grid, (3, 89). Its out-of-sample return (+50.0%) *loses* to buy-and-hold over the same window (+58.3%). Even the one robust-looking result is a regime artifact, not an edge.

---

## Project layout

```
backtester/
  data.py        load_csv / load_sample / load_yfinance / generate_gbm
  strategy.py    Strategy base class + EMACrossover (emits target fractions)
  engine.py      CostModel, run_backtest: the no-lookahead simulation loop
  metrics.py     Sharpe, max drawdown, turnover, PnL reconciliation
  analysis.py    buy_and_hold, compare_costs, parameter_grid, walk_forward
tests/           32 tests: lookahead, accounting, costs, published-result regression
notebooks/
  ema_backtest.ipynb   the end-to-end story, with equity curves before/after costs
data/
  sample_prices.csv    bundled AAPL daily OHLCV (so everything runs offline)
```

## How to run

Fresh clone. `pip install -r requirements.txt && pytest -q` runs 32 passing tests. CI runs the same suite on Python 3.11, 3.12 and 3.13. All headline numbers above are reproduced from the bundled sample data and pinned in [`tests/test_reference.py`](tests/test_reference.py), so if you make a change that moves any of them, it'll fail the build.

```bash
pip install -r requirements.txt

# the whole suite: lookahead, accounting, costs and the published numbers
pytest -q

# just the lookahead suite, the centerpiece: it fails if the engine can ever see the future
pytest -q tests/test_lookahead.py

# the full narrative with plots (needs `pip install jupyter`)
jupyter notebook notebooks/ema_backtest.ipynb
```

A minimal end-to-end run in code:

```python
from backtester import load_sample, EMACrossover, CostModel, run_backtest, compute_metrics

prices = load_sample("AAPL")                 # bundled offline data
target = EMACrossover(fast=5, slow=8).generate_signals(prices)

gross = run_backtest(prices, target, CostModel.frictionless())
net   = run_backtest(prices, target, CostModel())   # realistic frictions

print(compute_metrics(gross)["total_return"], "->", compute_metrics(net)["total_return"])
```

**Using your own data.** Swap `load_sample("AAPL")` for `load_yfinance("AAPL", start="2015-01-01")` (requires `pip install yfinance` and internet access). Or for `load_csv(path)` with any CSV that has `Date, Open, High, Low, Close` columns. Everything downstream is the same.

## Data caveat

The bundled sample is daily AAPL OHLCV extracted from `all_stocks_5yr.csv` in the public [`plotly/datasets`](https://github.com/plotly/datasets) mirror. It's chosen so the notebook and tests can run fully offline and reproducibly. It's split-adjusted but not dividend-adjusted, which understates the true buy-and-hold return. This makes the conclusion that the active strategy underperforms stronger, not weaker.
