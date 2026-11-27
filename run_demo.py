"""Run the full demo: synthetic data -> backtest -> walk-forward -> reports/.

    python run_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from data.generate_synthetic import make_gbm_ohlc  # noqa: E402
from papertuner_bt.engine import BacktestConfig, run_backtest  # noqa: E402
from papertuner_bt.metrics import compute_metrics, drawdown_series  # noqa: E402
from papertuner_bt.strategy import SMACross  # noqa: E402
from papertuner_bt.walkforward import stitch_oos_equity, walk_forward  # noqa: E402

REPORTS = ROOT / "reports"
SEED = 42
BLUE, GREY, ORANGE = "#0070C0", "#7F7F7F", "#E07B00"


class BuyAndHold:
    warmup = 0

    def on_bar(self, history):
        return 1.0


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def metrics_row(name: str, m: dict) -> str:
    wr = "-" if pd.isna(m["win_rate"]) else pct(m["win_rate"])
    return (
        f"| {name} | {pct(m['cagr'])} | {pct(m['max_drawdown'])} | "
        f"{m['sharpe']:.2f} | {wr} | {m['num_trades']} |"
    )


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    data = make_gbm_ohlc(seed=SEED)
    cfg = BacktestConfig()
    free = BacktestConfig(fee_rate=0.0, slippage=0.0)

    folds = walk_forward(data, config=cfg)
    oos_start = data.index.get_loc(folds[0].test_start)
    oos_end = data.index.get_loc(folds[-1].test_end)
    oos_slice = data.iloc[: oos_end + 1]

    # Same period for every comparison: the stitched out-of-sample window.
    wf_equity = stitch_oos_equity(folds, cfg.initial_cash)
    wf_trades = sum(f.oos_metrics["num_trades"] for f in folds)
    wf_m = compute_metrics(wf_equity)
    wf_m["num_trades"] = wf_trades
    wins = [f.oos_metrics["win_rate"] * f.oos_metrics["num_trades"] for f in folds
            if f.oos_metrics["num_trades"]]
    wf_m["win_rate"] = sum(wins) / wf_trades if wf_trades else float("nan")

    fixed = run_backtest(oos_slice, SMACross(20, 100), cfg, trade_start=oos_start)
    fixed_free = run_backtest(oos_slice, SMACross(20, 100), free, trade_start=oos_start)
    bh = run_backtest(oos_slice, BuyAndHold(), cfg, trade_start=oos_start)

    # In-sample "best on the whole history" (what NOT to report): optimise on all data.
    best = None
    for fast in (5, 10, 20, 40):
        for slow in (50, 100, 150):
            r = run_backtest(oos_slice, SMACross(fast, slow), cfg, trade_start=oos_start)
            s = compute_metrics(r.equity, r.trades)["sharpe"]
            if best is None or s > best[0]:
                best = (s, fast, slow, r)
    _, bf, bs, cheat = best

    rows = {
        "Walk-forward (out-of-sample)": wf_m,
        "Fixed SMA(20,100), with costs": compute_metrics(fixed.equity, fixed.trades),
        "Fixed SMA(20,100), zero costs": compute_metrics(fixed_free.equity, fixed_free.trades),
        f"Hindsight-best SMA({bf},{bs}) [biased]": compute_metrics(cheat.equity, cheat.trades),
        "Buy & hold": compute_metrics(bh.equity, bh.trades),
    }

    # ---------- figure 1: equity curves
    fig, ax = plt.subplots(figsize=(10, 4.8))
    norm = lambda s: s / s.iloc[0] * cfg.initial_cash  # noqa: E731
    ax.plot(norm(wf_equity), color=BLUE, lw=2.0, label="Walk-forward OOS (with costs)")
    ax.plot(norm(fixed.equity), color=ORANGE, lw=1.3, label="Fixed SMA(20,100) (with costs)")
    ax.plot(norm(bh.equity), color=GREY, lw=1.3, ls="--", label="Buy & hold")
    ax.set_title("Equity curve on SYNTHETIC GBM prices (seed 42)")
    ax.set_ylabel("Equity (start = 10,000)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", frameon=False)
    fig.text(0.99, 0.01, "Synthetic data. Not investment advice.", ha="right",
             fontsize=8, color=GREY)
    fig.tight_layout()
    fig.savefig(REPORTS / "equity_curve.png", dpi=130)
    plt.close(fig)

    # ---------- figure 2: drawdown
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(wf_equity.index, drawdown_series(wf_equity) * 100, 0,
                    color=BLUE, alpha=0.35, label="Walk-forward OOS")
    ax.plot(drawdown_series(bh.equity) * 100, color=GREY, lw=1.0, ls="--", label="Buy & hold")
    ax.set_title("Drawdown (%)")
    ax.set_ylabel("Drawdown from peak (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "drawdown.png", dpi=130)
    plt.close(fig)

    # ---------- figure 3: walk-forward folds
    fig, ax = plt.subplots(figsize=(10, 4.2))
    labels = [f"F{f.number}\n{f.test_start:%Y}\nSMA({f.fast},{f.slow})" for f in folds]
    x = range(len(folds))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [f.in_sample_sharpe for f in folds], w,
           color=GREY, label="In-sample Sharpe (train, optimised)")
    ax.bar([i + w / 2 for i in x], [f.oos_metrics["sharpe"] for f in folds], w,
           color=BLUE, label="Out-of-sample Sharpe (test, unseen)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Walk-forward folds: 3y train -> 1y test, rolling")
    ax.set_ylabel("Sharpe ratio")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "walkforward_folds.png", dpi=130)
    plt.close(fig)

    # ---------- report.md
    lines = [
        "# Backtest report (synthetic data)",
        "",
        "> This is a demo with synthetic data. Not investment advice. No performance guarantee.",
        "",
        f"- Data: {len(data)} daily bars of geometric Brownian motion "
        f"(mu=6%/yr, sigma=20%/yr, seed={SEED}). No real market data.",
        f"- Costs: fee {cfg.fee_rate * 1e4:.0f} bps per side + slippage "
        f"{cfg.slippage * 1e4:.0f} bps per fill. Orders fill at the next bar's open.",
        f"- Comparison window: out-of-sample period {folds[0].test_start:%Y-%m-%d} "
        f"to {folds[-1].test_end:%Y-%m-%d} ({len(folds)} folds).",
        "",
        "## Summary",
        "",
        "| Run | CAGR | MDD | Sharpe | Win rate | Trades |",
        "|---|---|---|---|---|---|",
        *[metrics_row(k, v) for k, v in rows.items()],
        "",
        "Reading guide: the **walk-forward** row is the honest estimate. The "
        "**hindsight-best** row picks parameters after seeing the whole test period, "
        "which is exactly the bias walk-forward removes. The zero-cost row shows how "
        "much fees and slippage eat.",
        "",
        "## Walk-forward folds",
        "",
        "| Fold | Train | Test | Chosen params | IS Sharpe | OOS Sharpe | OOS return | OOS MDD | Trades |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in folds:
        m = f.oos_metrics
        lines.append(
            f"| {f.number} | {f.train_start:%Y-%m}..{f.train_end:%Y-%m} | "
            f"{f.test_start:%Y-%m}..{f.test_end:%Y-%m} | SMA({f.fast},{f.slow}) | "
            f"{f.in_sample_sharpe:.2f} | {m['sharpe']:.2f} | {pct(m['total_return'])} | "
            f"{pct(m['max_drawdown'])} | {m['num_trades']} |"
        )
    lines += [
        "",
        "## Figures",
        "",
        "![Equity curve](equity_curve.png)",
        "",
        "![Drawdown](drawdown.png)",
        "",
        "![Walk-forward folds](walkforward_folds.png)",
        "",
        "Regenerate with `python run_demo.py`.",
        "",
    ]
    (REPORTS / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[10:10 + 2 + len(rows)]))
    print(f"\nreports written to {REPORTS.name}/")


if __name__ == "__main__":
    main()
