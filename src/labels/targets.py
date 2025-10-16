"""
MVP - Regression target utilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def k_ahead_log_return(close: pd.Series, k: int) -> pd.Series:
    """MVP - Compute k-step-ahead log return.

    Params:
        close: price series.
        k: forward horizon in bars.

    Returns:
        Series of forward log returns with NaNs at the tail for alignment.
    """
    return np.log(close.shift(-k) / close)
