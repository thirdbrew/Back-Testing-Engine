"""Signal generation.

A strategy's only job is to turn prices into a *target position*: a fraction of
equity in ``[-1, 1]``, decided at the close of each bar. It never sees cash,
fills or costs -- that separation is what lets the engine guarantee the
execution barrier on its own.

The one hard rule: ``generate_signals`` must be **causal**. The value at bar
``t`` may depend on bars ``0..t`` and nothing later. ``tests/test_lookahead.py``
enforces this by scrambling the future and asserting the past does not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class Strategy:
    """Base class: map a price frame to a target-position Series."""

    name = "strategy"

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        """Return target position fractions on ``prices.index``."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class EMACrossover(Strategy):
    """Long when EMA(fast) > EMA(slow), short when below, flat when equal.

    Both EMAs use ``ewm(span=..., adjust=False)`` over closes, which is a pure
    recursion over past and present values -- no centring, no future window.

    The first ``slow`` bars are forced flat. With ``adjust=False`` both EMAs are
    seeded from the single first close, so early on their difference measures
    how fast each one has escaped that shared seed, not the relationship between
    two moving averages. Trading it would be trading a warm-up artifact.
    """

    def __init__(self, fast: int = 5, slow: int = 8):
        if fast < 1 or slow < 1:
            raise ValueError("spans must be >= 1")
        if fast >= slow:
            raise ValueError(f"fast span ({fast}) must be < slow span ({slow})")
        self.fast = int(fast)
        self.slow = int(slow)
        self.name = f"EMA({fast}/{slow})"

    def generate_signals(self, prices: pd.DataFrame) -> pd.Series:
        close = prices["Close"].astype(float)
        ema_fast = close.ewm(span=self.fast, adjust=False).mean()
        ema_slow = close.ewm(span=self.slow, adjust=False).mean()
        target = pd.Series(np.sign(ema_fast - ema_slow),
                           index=prices.index, name="target").astype(float)
        target.iloc[: self.slow] = 0.0   # warm-up; see class docstring
        return target

    def __repr__(self) -> str:
        return f"EMACrossover(fast={self.fast}, slow={self.slow})"
