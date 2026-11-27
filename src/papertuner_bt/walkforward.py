"""Rolling walk-forward validation.

For each fold:
  * choose parameters on the in-sample (train) window only,
  * run the chosen parameters on the following out-of-sample (test) window,
    which the optimiser never saw.
The stitched out-of-sample equity is the honest estimate. The in-sample score
is shown next to it so the gap (overfitting) is visible.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import pandas as pd

from .engine import BacktestConfig, run_backtest
from .metrics import compute_metrics
from .strategy import SMACross


@dataclass
class Fold:
    number: int
    train_start: object
    train_end: object
    test_start: object
    test_end: object
    fast: int
    slow: int
    in_sample_sharpe: float
    oos_metrics: dict
    oos_equity: pd.Series


def _in_sample_sharpe(train: pd.DataFrame, fast: int, slow: int, config, warmup: int) -> float:
    res = run_backtest(train, SMACross(fast, slow), config, trade_start=warmup)
    return compute_metrics(res.equity, res.trades)["sharpe"]


def walk_forward(
    data: pd.DataFrame,
    fast_grid=(5, 10, 20, 40),
    slow_grid=(50, 100, 150),
    train_bars: int = 756,
    test_bars: int = 252,
    config: BacktestConfig | None = None,
) -> list[Fold]:
    config = config or BacktestConfig()
    max_slow = max(slow_grid)
    folds: list[Fold] = []
    start, k = 0, 1
    while start + train_bars + test_bars <= len(data):
        train_end = start + train_bars
        test_end = train_end + test_bars

        # In-sample parameter search: sees ONLY data[start:train_end].
        train = data.iloc[start:train_end]
        best = None
        for fast, slow in product(fast_grid, slow_grid):
            if fast >= slow:
                continue
            s = _in_sample_sharpe(train, fast, slow, config, warmup=max_slow)
            if best is None or s > best[0]:
                best = (s, fast, slow)
        is_sharpe, fast, slow = best

        # Out-of-sample: earlier bars are used only as indicator warm-up.
        # Trading (and equity) starts at train_end with fresh capital.
        warm_from = max(0, train_end - max_slow)
        window = data.iloc[warm_from:test_end]
        res = run_backtest(
            window, SMACross(fast, slow), config, trade_start=train_end - warm_from
        )

        folds.append(
            Fold(
                number=k,
                train_start=data.index[start],
                train_end=data.index[train_end - 1],
                test_start=data.index[train_end],
                test_end=data.index[test_end - 1],
                fast=fast,
                slow=slow,
                in_sample_sharpe=is_sharpe,
                oos_metrics=compute_metrics(res.equity, res.trades),
                oos_equity=res.equity,
            )
        )
        start += test_bars
        k += 1
    return folds


def stitch_oos_equity(folds: list[Fold], initial: float = 10_000.0) -> pd.Series:
    """Chain fold returns into one continuous out-of-sample equity curve."""
    pieces = []
    level = initial
    for f in folds:
        rel = f.oos_equity / f.oos_equity.iloc[0]
        pieces.append(rel * level)
        level = pieces[-1].iloc[-1]
    return pd.concat(pieces)
