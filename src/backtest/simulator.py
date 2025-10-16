"""
MVP - Vectorized backtest path simulator (returns space).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..costs.fees import apply_trade_costs


def simulate_path(
    weights: np.ndarray,
    returns: np.ndarray,
    prices: np.ndarray,
    costs_cfg: dict,
) -> tuple[pd.DataFrame, pd.Series]:
    """MVP - Compute net PnL with transaction costs.

    Params:
        weights: position array of length T.
        returns: realized return array of length T.
        prices: close price array (used for diagnostics/plots).
        costs_cfg: dict containing 'slippage_bps' and 'commission_bps'.

    Returns:
        Tuple of (ledger_df, equity_series).
    """
    weight_series = pd.Series(weights)
    return_series = pd.Series(returns)

    raw_pnl = weight_series.shift(1).fillna(0.0) * return_series
    costs = apply_trade_costs(
        weight_series.values,
        costs_cfg["slippage_bps"],
        costs_cfg["commission_bps"],
    )
    net_pnl = raw_pnl - costs
    equity = (1.0 + net_pnl).cumprod()

    ledger = pd.DataFrame(
        {
            "weight": weight_series,
            "raw": raw_pnl,
            "costs": costs,
            "net": net_pnl,
            "price": pd.Series(prices, index=weight_series.index),
        }
    )

    return ledger, equity
