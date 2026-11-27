"""PaperTuner backtest demo: a small, auditable event-driven backtester."""

from .engine import BacktestConfig, BacktestResult, run_backtest
from .metrics import compute_metrics
from .strategy import SMACross
from .walkforward import walk_forward

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "run_backtest",
    "compute_metrics",
    "SMACross",
    "walk_forward",
]
