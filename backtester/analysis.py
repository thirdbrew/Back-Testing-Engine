"""Benchmarks, cost sensitivity, and the two overfitting checks.

Nothing here re-implements accounting; every number comes back through
:func:`run_backtest` so a benchmark pays the same frictions on the same
schedule as the strategy it is being compared against.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .engine import CostModel, run_backtest
from .metrics import (METRIC_KEYS, compute_metrics, infer_periods_per_year,
                      sharpe_ratio)
from .strategy import EMACrossover


def buy_and_hold(prices: pd.DataFrame, cost_model: Optional[CostModel] = None,
                 initial_cash: float = 100_000.0) -> pd.Series:
    """Equity curve for buying once at the start and holding to the end.

    Buys at the first tradeable open -- bar 1, the same bar the engine's earliest
    possible fill lands on -- paying the same spread, slippage and commission any
    other fill would pay, then holds untouched to the last close.

    Deliberately *not* routed through :func:`run_backtest` with a constant target
    of 1.0. That path sizes on the previous bar's close and fills at this bar's
    open, so an overnight gap leaves residual cash: a benchmark that is quietly
    levered by the size of the gap. Buying with exactly the cash on hand is what
    "buy and hold" means, and it keeps the comparison fair.
    """
    cm = cost_model or CostModel()
    closes = prices["Close"].astype(float).to_numpy()
    n = len(prices)
    equity = np.full(n, float(initial_cash), dtype=float)

    if n > 1:
        fill = float(prices["Open"].astype(float).to_numpy()[1]) * (1.0 + cm.adverse)
        # Solve units * fill * (1 + fee) + fixed == initial_cash, i.e. spend the
        # whole account including what the commission takes.
        units = (initial_cash - cm.commission_fixed) / (fill * (1.0 + cm.commission_bps * 1e-4))
        if units <= 0.0:
            raise ValueError("costs exceed initial_cash; nothing left to buy with")
        equity[1:] = units * closes[1:]

    return pd.Series(equity, index=prices.index, name="buy_and_hold")


def compare_costs(prices: pd.DataFrame, target: pd.Series,
                  cost_model: Optional[CostModel] = None) -> pd.DataFrame:
    """Same signal, same bars, frictions on and off.

    The only difference between the two columns is the cost model, so ``delta``
    is the cost of trading and nothing else.
    """
    gross = run_backtest(prices, target, CostModel.frictionless())
    net = run_backtest(prices, target, cost_model or CostModel())

    ppy = infer_periods_per_year(prices.index)
    out = pd.DataFrame({
        "before_costs": pd.Series(compute_metrics(gross, ppy)),
        "after_costs": pd.Series(compute_metrics(net, ppy)),
    }).reindex(METRIC_KEYS)
    out["delta"] = out["after_costs"] - out["before_costs"]
    return out


def parameter_grid(prices: pd.DataFrame, fasts: Sequence[int], slows: Sequence[int],
                   metric: str = "sharpe",
                   cost_model: Optional[CostModel] = None) -> pd.DataFrame:
    """Sweep EMA spans and report ``metric`` for each pair.

    Cells where ``fast >= slow`` are left NaN -- the crossover is undefined
    there. A real edge shows up as a smooth, connected region; a noisy field
    with sign flips between neighbours is the fingerprint of overfitting.
    """
    cm = cost_model or CostModel()
    ppy = infer_periods_per_year(prices.index)
    grid = pd.DataFrame(np.nan,
                        index=pd.Index(list(fasts), name="fast"),
                        columns=pd.Index(list(slows), name="slow"), dtype=float)
    for f in fasts:
        for s in slows:
            if f >= s:
                continue
            target = EMACrossover(f, s).generate_signals(prices)
            result = run_backtest(prices, target, cm)
            grid.loc[f, s] = compute_metrics(result, ppy)[metric]
    return grid


def walk_forward(prices: pd.DataFrame, fasts: Sequence[int], slows: Sequence[int],
                 n_splits: int = 5, metric: str = "sharpe",
                 cost_model: Optional[CostModel] = None,
                 initial_cash: float = 100_000.0) -> Tuple[pd.DataFrame, pd.Series]:
    """Expanding-window walk-forward: tune in-sample, trade the next unseen block.

    The bars are cut into ``n_splits + 1`` equal blocks. Each fold trains on
    everything up to a boundary and trades the block after it, so no fold ever
    sees its own test data. The first block is never traded -- it exists only to
    give the first fold something to train on -- which is why ``n_splits=5``
    returns ``n_splits - 1`` rows.

    Each fold's chosen spans are then run over history up to the end of its test
    block, and only the test window is scored. Nothing about that peeks: the
    spans came from training data alone and the engine is causal. It means the
    book carries into the test block instead of being flattened at every
    boundary, which is both what a live system would do and what stops the
    measurement from paying a spurious re-entry each fold.

    The stitched curve compounds each fold's growth onto the last, so it
    contains only return the folds actually earned. Concatenating raw equity
    *levels* from separate runs would splice in a jump at every boundary and
    invent return out of the seam.

    Returns
    -------
    summary : one row per fold with the chosen spans and in/out-of-sample scores.
    oos : the stitched out-of-sample equity curve, rebased to ``initial_cash``.
    """
    cm = cost_model or CostModel()
    ppy = infer_periods_per_year(prices.index)
    n = len(prices)
    edges = np.linspace(0, n, n_splits + 2).astype(int)

    rows, segments = [], []
    for i in range(2, n_splits + 1):
        train = prices.iloc[: edges[i]]
        test_slice = slice(edges[i], edges[i + 1])

        best = None
        for f in fasts:
            for s in slows:
                if f >= s:
                    continue
                tr_target = EMACrossover(f, s).generate_signals(train)
                score = compute_metrics(run_backtest(train, tr_target, cm), ppy)[metric]
                if np.isfinite(score) and (best is None or score > best[0]):
                    best = (score, f, s)
        if best is None:
            continue
        in_sample, fast, slow = best

        # Run through the end of the test block, then score only that window.
        through_test = prices.iloc[: edges[i + 1]]
        oos_result = run_backtest(through_test,
                                  EMACrossover(fast, slow).generate_signals(through_test),
                                  cm, initial_cash=initial_cash)
        window = oos_result.equity.iloc[test_slice]
        growth = window / float(window.iloc[0])

        rows.append({
            "fold": i, "train_bars": int(edges[i]),
            "test_bars": int(edges[i + 1] - edges[i]),
            "chosen_fast": fast, "chosen_slow": slow,
            "in_sample_sharpe": in_sample,
            "oos_sharpe": sharpe_ratio(window.pct_change().fillna(0.0), ppy),
            "oos_return": float(growth.iloc[-1] - 1.0),
        })
        segments.append(growth)

    summary = pd.DataFrame(rows)
    if not segments:
        return summary, pd.Series(dtype=float, name="oos_equity")

    # Compound the folds: each block's growth continues from where the last ended.
    stitched, level = [], 1.0
    for seg in segments:
        stitched.append(seg * level)
        level = float(stitched[-1].iloc[-1])
    oos = pd.concat(stitched) * initial_cash
    return summary, oos.rename("oos_equity")
