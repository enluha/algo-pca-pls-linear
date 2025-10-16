"""
MVP - Core technical features (numpy-first).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close: pd.Series, period: int) -> pd.Series:
    """MVP - Vectorized RSI calculation.

    Params:
        close: price series indexed by datetime.
        period: lookback window for RSI.

    Returns:
        RSI series scaled 0-100 aligned with `close`.
    """
    delta = close.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up, index=close.index).ewm(alpha=1 / period, adjust=False).mean()
    roll_down = pd.Series(down, index=close.index).ewm(alpha=1 / period, adjust=False).mean()
    rs = roll_up / (roll_down + 1e-12)
    return 100 - (100 / (1 + rs))


def log_returns(close: pd.Series, lag: int = 1) -> pd.Series:
    """MVP - Log return over `lag` bars.

    Params:
        close: price series.
        lag: positive integer offset.

    Returns:
        Series of log returns.
    """
    return np.log(close / close.shift(lag))


def ewma_vol(returns: pd.Series, span: int) -> pd.Series:
    """MVP - EWMA volatility estimator (standard deviation).

    Params:
        returns: return series.
        span: EWMA span parameter.

    Returns:
        Series of EWMA volatility values.
    """
    return returns.ewm(span=span, adjust=False).std()
