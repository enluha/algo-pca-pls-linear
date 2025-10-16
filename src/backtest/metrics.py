"""
MVP - Risk/return metrics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe(net_ret: np.ndarray, freq_per_year: int) -> float:
    """MVP - Annualized Sharpe ratio."""
    mean_ret = np.nanmean(net_ret) * freq_per_year
    std_ret = np.nanstd(net_ret) * np.sqrt(freq_per_year) + 1e-12
    return float(mean_ret / std_ret)


def max_drawdown(equity: pd.Series) -> float:
    """MVP - Maximum drawdown from equity curve."""
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def summarize(ledger: pd.DataFrame, equity: pd.Series) -> dict:
    """MVP - Collect basic performance stats.

    Params:
        ledger: DataFrame from simulator.
        equity: cumulative equity curve.

    Returns:
        Dictionary with Sharpe, max drawdown, and final equity.
    """
    if "net" in ledger.columns:
        net_series = ledger["net"]
    else:
        net_cols = [col for col in ledger.columns if col.startswith("net_log_return")]
        if not net_cols:
            raise KeyError("Ledger missing net return column.")
        net_series = ledger[net_cols[0]]

    net = net_series.dropna().to_numpy()
    return {
        "sharpe_365d": sharpe(net, 365 * 24),  # assuming hourly bars
        "max_drawdown": max_drawdown(equity),
        "final_equity": float(equity.iloc[-1]),
    }
