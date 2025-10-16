"""
MVP - Cost-aware threshold selection on validation window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ewma_vol_series(ret: np.ndarray, span: int) -> np.ndarray:
    """MVP - EWMA volatility on numpy array returns."""
    return pd.Series(ret).ewm(span=span, adjust=False).std().to_numpy()


def vol_target(signal: np.ndarray, vol: np.ndarray, risk_aversion: float = 1.0, w_max: float = 1.0) -> np.ndarray:
    """MVP - Simple volatility-targeted weights from discrete signal."""
    vol = np.clip(vol, 1e-6, None)
    weights = signal / (risk_aversion * vol)
    return np.clip(weights, -w_max, w_max)


def select_thresholds(
    yhat_valid: np.ndarray,
    ret_valid: np.ndarray,
    vol_span: int,
    slippage_bps: float,
    commission_bps: float,
) -> tuple[float, float]:
    """MVP - Grid-search percentiles for long/short decision bounds.

    Params:
        yhat_valid: model predictions on validation window.
        ret_valid: realized returns on validation window.
        vol_span: EWMA span for volatility targeting.
        slippage_bps: slippage per side.
        commission_bps: commission per side.

    Returns:
        Tuple of (tau_lo, tau_hi) thresholds in prediction units.
    """
    percentiles = np.arange(60, 96, 5)  # 60..95 inclusive step 5
    best = None
    cost_per_side = (slippage_bps + commission_bps) / 1e4

    for percentile in percentiles:
        tau_hi = np.percentile(yhat_valid, percentile)
        tau_lo = np.percentile(yhat_valid, 100 - percentile)
        signal = np.where(yhat_valid >= tau_hi, 1, np.where(yhat_valid <= tau_lo, -1, 0))

        vol = ewma_vol_series(ret_valid, vol_span)
        weights = vol_target(signal, vol)

        pnl = weights[:-1] * ret_valid[1:]
        costs = np.abs(np.diff(np.insert(signal, 0, 0))) * cost_per_side
        net = pnl - costs[1 : len(pnl) + 1]
        sharpe = net.mean() / (net.std() + 1e-12)

        if best is None or sharpe > best[0]:
            best = (sharpe, tau_lo, tau_hi)

    assert best is not None, "Validation set returned empty best threshold search."
    return best[1], best[2]
