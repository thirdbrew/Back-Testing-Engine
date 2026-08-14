"""Accounting and cost invariants.

The lookahead suite proves the engine cannot see the future. These prove that
what it does see, it books correctly: cash reconciles exactly, frictions only
ever subtract, and a position flip is one fill and one closed trade.

Like the lookahead tests these are property-based -- they assert identities that
must hold for any input, not numbers that happened to come out of one run.
"""

import numpy as np
import pandas as pd
import pytest

from backtester import (CostModel, EMACrossover, buy_and_hold, compute_metrics,
                        generate_gbm, max_drawdown, reconcile_pnl, run_backtest,
                        sharpe_ratio)


def _prices(n=250, seed=11):
    return generate_gbm(n=n, seed=seed)


def _signal(prices, fast=5, slow=8):
    return EMACrossover(fast, slow).generate_signals(prices)


def test_equity_identity_holds_every_bar():
    """equity == cash + position * close, exactly, at every bar."""
    prices = _prices()
    res = run_backtest(prices, _signal(prices), CostModel())
    rebuilt = res.cash + res.position * prices["Close"]
    assert np.abs(res.equity.to_numpy() - rebuilt.to_numpy()).max() == 0.0


def test_reconcile_pnl_residuals_are_zero():
    """Rebuilding equity from trade PnL agrees with the cash ledger."""
    prices = _prices()
    res = run_backtest(prices, _signal(prices), CostModel())
    resid = reconcile_pnl(res, verbose=False)
    assert resid["cash_residual"] == 0.0
    # Trade path accumulates float error over many round trips; it is a residual,
    # not an exact identity, so scale the tolerance to the account size.
    assert abs(resid["trade_residual"]) < 1e-6 * res.initial_cash


def test_costs_only_ever_subtract():
    """The same signal must never earn more after frictions than before."""
    prices = _prices()
    target = _signal(prices)
    gross = run_backtest(prices, target, CostModel.frictionless())
    net = run_backtest(prices, target, CostModel())
    assert net.equity.iloc[-1] < gross.equity.iloc[-1]


def test_heavier_costs_are_monotonically_worse():
    """Raising friction can only ever reduce the final equity."""
    prices = _prices()
    target = _signal(prices)
    finals = [
        run_backtest(prices, target,
                     CostModel(half_spread_bps=b, slippage_bps=b, commission_bps=b)
                     ).equity.iloc[-1]
        for b in (0.0, 1.0, 5.0, 20.0)
    ]
    assert finals == sorted(finals, reverse=True)


def test_buy_side_pays_up_and_sell_side_pays_down():
    """Fills are adverse in the direction of the trade, never favourable."""
    prices = _prices(n=60, seed=3)
    opens = prices["Open"].to_numpy(float)
    target = pd.Series(0.0, index=prices.index)
    target.iloc[10:30] = 1.0     # buy at bar 11
    target.iloc[30:] = -1.0      # flip (net sell) at bar 31

    res = run_backtest(prices, target, CostModel())
    for fill in res.fills:
        if fill.dq > 0:
            assert fill.price > opens[fill.bar]
        else:
            assert fill.price < opens[fill.bar]
        assert fill.commission >= 0.0


def test_flip_is_one_fill_and_one_closed_trade():
    """Long -> short crosses zero in a single fill and books exactly one trade."""
    prices = _prices(n=60, seed=5)
    target = pd.Series(0.0, index=prices.index)
    target.iloc[10:30] = 1.0
    target.iloc[30:] = -1.0

    res = run_backtest(prices, target, CostModel())
    assert len(res.fills) == 2                  # open long, then flip
    assert len(res.trades) == 1                 # only the long round trip closed
    assert res.trades[0].direction == 1
    assert res.position.iloc[-1] < 0.0          # left holding the short


def test_leverage_cap_and_short_ban_bind_on_exposure():
    """max_leverage / allow_short constrain what is traded, not what is reported."""
    prices = _prices(n=80, seed=7)
    target = pd.Series(3.0, index=prices.index)
    target.iloc[40:] = -3.0

    res = run_backtest(prices, target, CostModel.frictionless(),
                       max_leverage=1.0, allow_short=False)
    # .target is the raw request; .exposure is what the engine actually held.
    assert res.target.max() == 3.0
    assert (res.position >= 0.0).all()
    assert res.exposure.max() <= 1.5   # 1.0 target, plus room for an overnight gap


def test_no_trades_means_no_costs():
    """A flat target pays nothing, whatever the cost model says."""
    prices = _prices(n=120, seed=13)
    expensive = CostModel(half_spread_bps=50, slippage_bps=50,
                          commission_bps=50, commission_fixed=100)
    res = run_backtest(prices, pd.Series(0.0, index=prices.index), expensive)
    assert res.total_traded_notional == 0.0
    assert res.equity.iloc[-1] == res.initial_cash


def test_metrics_agree_with_the_curve_they_describe():
    """compute_metrics must not drift from the equity series it summarises."""
    prices = _prices()
    res = run_backtest(prices, _signal(prices), CostModel())
    m = compute_metrics(res)

    assert m["final_equity"] == pytest.approx(res.equity.iloc[-1])
    assert m["total_return"] == pytest.approx(res.equity.iloc[-1] / res.initial_cash - 1)
    assert m["max_drawdown"] == pytest.approx(max_drawdown(res.equity))
    assert m["sharpe"] == pytest.approx(sharpe_ratio(res.returns, 252.0))
    assert m["n_trades"] == len(res.trades)
    assert m["max_drawdown"] <= 0.0


def test_buy_and_hold_is_fully_invested_and_trades_once():
    """The benchmark must not be quietly levered by leftover cash."""
    prices = _prices(n=200, seed=17)
    curve = buy_and_hold(prices, CostModel())

    # Fully invested => the curve is proportional to price after the entry bar.
    ratio = curve.iloc[1:] / prices["Close"].iloc[1:]
    assert np.allclose(ratio.to_numpy(), ratio.iloc[0])
    # And it pays for the privilege: costs leave it behind a frictionless entry.
    assert curve.iloc[-1] < buy_and_hold(prices, CostModel.frictionless()).iloc[-1]


def test_ema_crossover_targets_are_bounded_and_start_flat():
    """Signals stay in [-1, 1] and never trade the EMA warm-up."""
    prices = _prices()
    target = _signal(prices, fast=5, slow=8)
    assert target.abs().max() <= 1.0
    assert (target.iloc[:8] == 0.0).all()
    assert target.index.equals(prices.index)


def test_ema_crossover_rejects_degenerate_spans():
    with pytest.raises(ValueError):
        EMACrossover(8, 8)
    with pytest.raises(ValueError):
        EMACrossover(10, 5)
