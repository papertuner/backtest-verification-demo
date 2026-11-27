"""Event-driven, bar-by-bar backtest engine.

Rules that keep the simulation honest:

1. The strategy only ever sees bars up to and including the current bar
   (a slice of past data). It cannot index into the future.
2. A decision made on bar t (using bar t's close) is filled at the OPEN of
   bar t+1. There is no same-bar fill on a price the strategy already used.
3. Every fill pays slippage (price moved against us) and a proportional fee.
4. Equity is marked to market on each bar's close.

The engine is long/flat (target weight 0 or 1) to keep the accounting easy
to audit. Extending to short or fractional weights only changes the fill step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd


class Strategy(Protocol):
    warmup: int

    def on_bar(self, history: pd.DataFrame) -> float:
        """Return the target weight (0.0 = flat, 1.0 = fully long)."""


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 10_000.0
    fee_rate: float = 0.0005  # 5 bps per side, charged on traded notional
    slippage: float = 0.0005  # 5 bps adverse price move per fill


@dataclass
class Trade:
    entry_index: int
    entry_price: float
    exit_index: int | None = None
    exit_price: float | None = None
    fees: float = 0.0

    @property
    def closed(self) -> bool:
        return self.exit_index is not None

    @property
    def pnl_pct(self) -> float:
        """Round-trip return after slippage (fees are tracked separately)."""
        if not self.closed:
            return float("nan")
        return self.exit_price / self.entry_price - 1.0


@dataclass
class BacktestResult:
    equity: pd.Series
    position: pd.Series
    trades: list[Trade] = field(default_factory=list)
    total_fees: float = 0.0
    fills: list[dict] = field(default_factory=list)


def _validate(data: pd.DataFrame) -> None:
    missing = {"open", "close"} - set(data.columns)
    if missing:
        raise ValueError(f"data is missing columns: {sorted(missing)}")
    if data[["open", "close"]].isna().any().any():
        raise ValueError("data contains NaN prices")
    if not data.index.is_monotonic_increasing:
        raise ValueError("data index must be sorted in time order")


def run_backtest(
    data: pd.DataFrame,
    strategy: Strategy,
    config: BacktestConfig | None = None,
    trade_start: int = 0,
) -> BacktestResult:
    """Run `strategy` over `data` bar by bar.

    `trade_start` lets the strategy warm up on earlier bars without trading.
    Equity is reported only from `trade_start` onward (walk-forward uses this
    so each out-of-sample window starts flat with fresh capital).
    """
    config = config or BacktestConfig()
    _validate(data)

    opens = data["open"].to_numpy(dtype=float)
    closes = data["close"].to_numpy(dtype=float)
    n = len(data)

    cash = config.initial_cash
    units = 0.0
    pending_target: float | None = None
    total_fees = 0.0
    trades: list[Trade] = []
    fills: list[dict] = []

    equity = np.full(n, np.nan)
    position = np.zeros(n)

    for i in range(n):
        # 1) Fill the order decided on the previous bar at THIS bar's open.
        if pending_target is not None:
            current = 1.0 if units > 0 else 0.0
            if pending_target != current:
                if pending_target > current:  # buy with all cash
                    price = opens[i] * (1.0 + config.slippage)
                    units = cash / (price * (1.0 + config.fee_rate))
                    fee = units * price * config.fee_rate
                    cash = 0.0
                    trades.append(Trade(entry_index=i, entry_price=price, fees=fee))
                    side = "buy"
                else:  # sell everything
                    price = opens[i] * (1.0 - config.slippage)
                    notional = units * price
                    fee = notional * config.fee_rate
                    cash = notional - fee
                    units = 0.0
                    last = trades[-1]
                    last.exit_index, last.exit_price = i, price
                    last.fees += fee
                    side = "sell"
                total_fees += fee
                fills.append({"index": i, "side": side, "price": price, "fee": fee})
            pending_target = None

        # 2) Mark to market on the close.
        equity[i] = cash + units * closes[i]
        position[i] = 1.0 if units > 0 else 0.0

        # 3) Strategy decides using ONLY bars [0..i]. The order fills next bar.
        if i >= trade_start and i + 1 < n:
            history = data.iloc[: i + 1]
            target = float(strategy.on_bar(history))
            if target not in (0.0, 1.0):
                raise ValueError("this demo engine supports target weights 0 or 1")
            pending_target = target

    idx = data.index
    eq = pd.Series(equity, index=idx, name="equity").iloc[trade_start:]
    pos = pd.Series(position, index=idx, name="position").iloc[trade_start:]
    return BacktestResult(
        equity=eq, position=pos, trades=trades, total_fees=total_fees, fills=fills
    )
