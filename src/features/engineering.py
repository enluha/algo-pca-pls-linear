"""
MVP - Assemble feature matrix; include volume-derived features when available.
"""

import pandas as pd
import numpy as np
from .technical import rsi, log_returns, ewma_vol

def _zscore(s: pd.Series, eps: float = 1e-12) -> pd.Series:
    return (s - s.mean()) / (s.std() + eps)

def assemble_features(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"]
    X = pd.DataFrame(index=df.index)

    # Returns / volatility
    X["ret_1"]  = log_returns(close, 1)
    X["ret_3"]  = log_returns(close, 3)
    X["ret_6"]  = log_returns(close, 6)
    X["ret_12"] = log_returns(close, 12)
    X["ewma_vol_20"] = ewma_vol(X["ret_1"], span=20)

    # RSI set
    X["rsi_6"]  = rsi(close, 6)
    X["rsi_14"] = rsi(close, 14)
    X["rsi_21"] = rsi(close, 21)

    # --- Volume features if present ---
    if "volume" in df.columns:
        vol = pd.to_numeric(df["volume"], errors="coerce")
        X["vol_z"] = _zscore(vol)
        X["vol_chg"] = vol.pct_change()
        X["dollar_vol"] = (vol * close).pct_change()  # relative change
    if "taker_buy_volume" in df.columns and "volume" in df.columns:
        vb = pd.to_numeric(df["taker_buy_volume"], errors="coerce")
        vol = pd.to_numeric(df["volume"], errors="coerce").replace(0, np.nan)
        X["taker_buy_ratio"] = (vb / vol).clip(0, 1)
    if "number_of_trades" in df.columns:
        trades = pd.to_numeric(df["number_of_trades"], errors="coerce")
        X["trades_z"] = _zscore(trades)

    return X
