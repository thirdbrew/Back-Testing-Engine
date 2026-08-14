"""A small, auditable backtester for single-asset, bar-by-bar simulation.

The point of this package is trustworthy accounting, not a profitable strategy.
Three properties are load-bearing, and everything else is negotiable:

1. **No lookahead.** A target decided at the close of bar ``t`` can only be
   filled at the open of bar ``t+1``. There is exactly one place in
   :mod:`backtester.engine` where a decision becomes a fill.
2. **Cash is the single source of truth.** ``equity == cash + position * close``
   holds exactly at every bar; :func:`reconcile_pnl` proves it two ways.
3. **Frictions always work against you.** Spread, slippage and commission are
   applied adverse to the trader, which is the honest direction.

Typical use::

    from backtester import load_sample, EMACrossover, CostModel, run_backtest

    prices = load_sample("AAPL")
    target = EMACrossover(fast=5, slow=8).generate_signals(prices)
    net = run_backtest(prices, target, CostModel())
"""

from __future__ import annotations

from .analysis import buy_and_hold, compare_costs, parameter_grid, walk_forward
from .data import generate_gbm, load_csv, load_sample, load_yfinance
from .engine import BacktestResult, CostModel, Fill, Trade, run_backtest
from .metrics import (METRIC_KEYS, annualised_turnover, compute_metrics,
                      infer_periods_per_year, max_drawdown, reconcile_pnl,
                      sharpe_ratio)
from .strategy import EMACrossover, Strategy

__version__ = "0.1.0"

__all__ = [
    # data
    "load_csv", "load_sample", "load_yfinance", "generate_gbm",
    # strategy
    "Strategy", "EMACrossover",
    # engine
    "CostModel", "Fill", "Trade", "BacktestResult", "run_backtest",
    # metrics
    "compute_metrics", "sharpe_ratio", "max_drawdown", "infer_periods_per_year",
    "reconcile_pnl", "annualised_turnover", "METRIC_KEYS",
    # analysis
    "buy_and_hold", "compare_costs", "parameter_grid", "walk_forward",
]
