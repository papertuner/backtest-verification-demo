import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import make_gbm_ohlc
from papertuner_bt.engine import BacktestConfig, run_backtest
from papertuner_bt.metrics import compute_metrics, max_drawdown
from papertuner_bt.strategy import SMACross
from papertuner_bt.walkforward import walk_forward

ZERO_COST = BacktestConfig(fee_rate=0.0, slippage=0.0)


def flat_prices(n=10, price=100.0):
    idx = pd.bdate_range("2000-01-03", periods=n)
    return pd.DataFrame({"open": price, "close": price}, index=idx)


class Scripted:
    """Goes long on bar `buy_at`, flat on bar `sell_at`; records what it saw."""

    warmup = 0

    def __init__(self, buy_at, sell_at=None):
        self.buy_at, self.sell_at = buy_at, sell_at
        self.seen_lengths = []
        self.seen_last_index = []
        self.pos = 0.0

    def on_bar(self, history):
        i = len(history) - 1
        self.seen_lengths.append(len(history))
        self.seen_last_index.append(history.index[-1])
        if i == self.buy_at:
            self.pos = 1.0
        if self.sell_at is not None and i == self.sell_at:
            self.pos = 0.0
        return self.pos


# ---------------------------------------------------------------- look-ahead


def test_strategy_only_sees_past_and_current_bar():
    data = make_gbm_ohlc(n_bars=50)
    strat = Scripted(buy_at=5)
    run_backtest(data, strat, ZERO_COST)
    # on decision step i the strategy got exactly bars 0..i, never bar i+1
    assert strat.seen_lengths == list(range(1, len(data)))
    assert strat.seen_last_index == list(data.index[:-1])


def test_signal_on_bar_t_fills_at_open_of_t_plus_1():
    data = make_gbm_ohlc(n_bars=30)
    cfg = BacktestConfig(fee_rate=0.0, slippage=0.001)
    res = run_backtest(data, Scripted(buy_at=10, sell_at=20), cfg)
    buy, sell = res.fills
    assert buy["index"] == 11 and sell["index"] == 21
    assert buy["price"] == pytest.approx(data["open"].iloc[11] * 1.001)
    assert sell["price"] == pytest.approx(data["open"].iloc[21] * 0.999)


def test_changing_future_prices_does_not_change_past_results():
    data = make_gbm_ohlc(n_bars=400)
    base = run_backtest(data, SMACross(10, 50))

    cut = 250
    shocked = data.copy()
    shocked.iloc[cut + 1 :] *= 3.0  # rewrite everything after bar `cut`
    other = run_backtest(shocked, SMACross(10, 50))

    pd.testing.assert_series_equal(base.equity.iloc[: cut + 1], other.equity.iloc[: cut + 1])
    pd.testing.assert_series_equal(base.position.iloc[: cut + 1], other.position.iloc[: cut + 1])


def test_walk_forward_test_window_is_after_train_window():
    data = make_gbm_ohlc(n_bars=252 * 6)
    folds = walk_forward(data, fast_grid=(10, 20), slow_grid=(50, 100))
    assert len(folds) >= 2
    for f in folds:
        assert f.train_end < f.test_start
        assert f.oos_equity.index[0] == f.test_start


# ------------------------------------------------------------ fees/slippage


def test_round_trip_fee_is_charged_exactly():
    fee = 0.001
    cash = 10_000.0
    cfg = BacktestConfig(initial_cash=cash, fee_rate=fee, slippage=0.0)
    res = run_backtest(flat_prices(), Scripted(buy_at=1, sell_at=4), cfg)

    expected_fees = 2 * cash * fee / (1 + fee)
    assert res.total_fees == pytest.approx(expected_fees)
    assert res.equity.iloc[-1] == pytest.approx(cash - expected_fees)
    assert res.equity.iloc[-1] == pytest.approx(cash * (1 - fee) / (1 + fee))


def test_slippage_moves_fill_price_against_us():
    slip = 0.002
    cash = 10_000.0
    cfg = BacktestConfig(initial_cash=cash, fee_rate=0.0, slippage=slip)
    res = run_backtest(flat_prices(), Scripted(buy_at=1, sell_at=4), cfg)
    assert res.equity.iloc[-1] == pytest.approx(cash * (1 - slip) / (1 + slip))
    assert res.trades[0].pnl_pct < 0


def test_costs_strictly_reduce_result():
    data = make_gbm_ohlc(n_bars=800)
    free = run_backtest(data, SMACross(10, 50), ZERO_COST)
    paid = run_backtest(data, SMACross(10, 50), BacktestConfig())
    assert len(paid.trades) > 0
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]


def test_zero_cost_buy_and_hold_tracks_price():
    data = make_gbm_ohlc(n_bars=100)
    res = run_backtest(data, Scripted(buy_at=0), ZERO_COST)
    expected = 10_000.0 / data["open"].iloc[1] * data["close"].iloc[1:]
    np.testing.assert_allclose(res.equity.iloc[1:].to_numpy(), expected.to_numpy())


# ------------------------------------------------------------------ metrics


def test_max_drawdown_known_series():
    eq = pd.Series([100, 120, 90, 130, 65])
    assert max_drawdown(eq) == pytest.approx(65 / 130 - 1)


def test_metrics_counts_closed_trades_and_win_rate():
    data = make_gbm_ohlc(n_bars=600)
    res = run_backtest(data, SMACross(10, 50))
    m = compute_metrics(res.equity, res.trades)
    closed = [t for t in res.trades if t.closed]
    assert m["num_trades"] == len(closed)
    assert 0.0 <= m["win_rate"] <= 1.0
    assert m["max_drawdown"] <= 0.0


def test_synthetic_data_is_reproducible():
    a = make_gbm_ohlc(seed=7, n_bars=50)
    b = make_gbm_ohlc(seed=7, n_bars=50)
    pd.testing.assert_frame_equal(a, b)
