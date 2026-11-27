"""Textbook example strategy: simple moving-average crossover.

This is a teaching example, not a recommended trading rule.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class SMACross:
    fast: int = 20
    slow: int = 100

    def __post_init__(self) -> None:
        if not 0 < self.fast < self.slow:
            raise ValueError("require 0 < fast < slow")

    @property
    def warmup(self) -> int:
        return self.slow

    def on_bar(self, history: pd.DataFrame) -> float:
        closes = history["close"].to_numpy()
        if len(closes) < self.slow:
            return 0.0
        fast_ma = closes[-self.fast :].mean()
        slow_ma = closes[-self.slow :].mean()
        return 1.0 if fast_ma > slow_ma else 0.0
