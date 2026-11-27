"""Performance metrics computed from an equity curve and a trade list."""

from __future__ import annotations

import numpy as np
import pandas as pd

BARS_PER_YEAR = 252


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).min())


def compute_metrics(equity: pd.Series, trades=None, bars_per_year: int = BARS_PER_YEAR) -> dict:
    """CAGR, MDD, Sharpe (rf = 0), win rate and number of closed trades."""
    equity = equity.dropna()
    rets = equity.pct_change().dropna()
    years = max(len(rets), 1) / bars_per_year
    total = equity.iloc[-1] / equity.iloc[0] - 1.0
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1 else -1.0
    std = rets.std(ddof=1)
    sharpe = float(rets.mean() / std * np.sqrt(bars_per_year)) if std > 0 else 0.0

    closed = [t for t in (trades or []) if t.closed]
    wins = sum(1 for t in closed if t.pnl_pct > 0)
    return {
        "total_return": float(total),
        "cagr": float(cagr),
        "max_drawdown": max_drawdown(equity),
        "sharpe": sharpe,
        "win_rate": wins / len(closed) if closed else float("nan"),
        "num_trades": len(closed),
    }
