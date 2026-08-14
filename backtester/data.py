"""Price data loaders.

Every loader returns the same shape -- a ``DatetimeIndex`` named ``Date`` and
float columns ``Open, High, Low, Close, Volume`` -- so the engine, the
strategies and the analysis helpers never have to care where the bars came
from.

The bundled sample keeps the notebook and the test suite runnable offline; the
network loaders are strictly opt-in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
REQUIRED = ["Open", "Close"]

# The sample data lives at the repo root, not inside the package, because it is
# documentation of the worked example as much as it is a fixture.
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_SAMPLES = {"AAPL": "sample_prices.csv"}


def _normalise(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    """Title-case known columns, index by date, sort, and coerce to float.

    Accepts the lower-case column names used by most public CSV mirrors as well
    as the title-case ones used throughout this project.
    """
    canon = {c.lower(): c for c in OHLCV}
    canon[date_col.lower()] = date_col
    df = df.rename(columns={c: canon.get(str(c).lower(), c) for c in df.columns})

    if date_col not in df.columns:
        raise ValueError(f"no {date_col!r} column; found {list(df.columns)}")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s) {missing}; found {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df.index.name = "Date"

    keep = [c for c in OHLCV if c in df.columns]
    # Float everywhere: the lookahead tests scale whole row-slices by a float
    # array, which an integer Volume column would reject.
    return df[keep].astype(float)


def load_csv(path, date_col: str = "Date") -> pd.DataFrame:
    """Load OHLC(V) bars from a CSV with ``Date, Open, High, Low, Close`` columns."""
    return _normalise(pd.read_csv(path), date_col=date_col)


def load_sample(symbol: str = "AAPL") -> pd.DataFrame:
    """Load the bundled offline sample.

    Daily AAPL, 1,259 bars, 2013-02-08 to 2018-02-07, sourced from the public
    ``plotly/datasets`` ``all_stocks_5yr.csv`` mirror. Split-adjusted but **not**
    dividend-adjusted, which understates buy-and-hold -- see the data caveat in
    the README.
    """
    key = symbol.upper()
    if key not in _SAMPLES:
        raise KeyError(f"no bundled sample for {symbol!r}; available: {sorted(_SAMPLES)}")
    path = _DATA_DIR / _SAMPLES[key]
    if not path.exists():
        raise FileNotFoundError(f"bundled sample missing at {path}")
    return load_csv(path)


def load_yfinance(symbol: str, start: Optional[str] = None,
                  end: Optional[str] = None, **kwargs) -> pd.DataFrame:
    """Download bars via ``yfinance`` (optional dependency, needs network)."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "load_yfinance requires the optional 'yfinance' package: pip install yfinance"
        ) from exc

    raw = yf.download(symbol, start=start, end=end, progress=False,
                      auto_adjust=False, **kwargs)
    if raw is None or len(raw) == 0:
        raise ValueError(f"yfinance returned no rows for {symbol!r}")
    if isinstance(raw.columns, pd.MultiIndex):  # pragma: no cover - network shape
        raw.columns = raw.columns.get_level_values(0)
    return _normalise(raw.reset_index().rename(columns={"index": "Date"}))


def generate_gbm(n: int = 500, seed: Optional[int] = None, s0: float = 100.0,
                 mu: float = 0.05, sigma: float = 0.20,
                 periods_per_year: int = 252, start: str = "2015-01-01",
                 intrabar: float = 0.4, gap: float = 0.3) -> pd.DataFrame:
    """Synthetic geometric-Brownian-motion OHLCV bars.

    Used by the test suite so the invariants can be probed on data with known
    provenance and no market structure to hide behind. ``seed`` makes a run
    reproducible.

    Parameters
    ----------
    n : number of bars.
    seed : seed for ``numpy.random.default_rng``.
    s0 : starting price.
    mu, sigma : annualised drift and volatility of the close-to-close process.
    periods_per_year : bars per year, used to scale ``mu`` and ``sigma``.
    start : first bar date; bars are business days from there.
    intrabar : high/low extension as a fraction of the per-bar sigma.
    gap : overnight open gap as a fraction of the per-bar sigma.
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year
    step = sigma * np.sqrt(dt)

    shocks = rng.normal((mu - 0.5 * sigma ** 2) * dt, step, n)
    close = s0 * np.exp(np.cumsum(shocks))

    prev_close = np.concatenate([[s0], close[:-1]])
    open_ = prev_close * np.exp(rng.normal(0.0, step * gap, n))

    hi_base = np.maximum(open_, close)
    lo_base = np.minimum(open_, close)
    high = hi_base * np.exp(np.abs(rng.normal(0.0, step * intrabar, n)))
    low = lo_base * np.exp(-np.abs(rng.normal(0.0, step * intrabar, n)))

    volume = rng.lognormal(mean=np.log(1e6), sigma=0.35, size=n)

    idx = pd.bdate_range(start=start, periods=n, name="Date")
    return pd.DataFrame({"Open": open_, "High": high, "Low": low,
                         "Close": close, "Volume": volume}, index=idx).astype(float)
