# Backtest report (synthetic data)

> This is a demo with synthetic data. Not investment advice. No performance guarantee.

- Data: 2520 daily bars of geometric Brownian motion (mu=6%/yr, sigma=20%/yr, seed=42). No real market data.
- Costs: fee 5 bps per side + slippage 5 bps per fill. Orders fill at the next bar's open.
- Comparison window: out-of-sample period 2002-11-26 to 2009-08-28 (7 folds).

## Summary

| Run | CAGR | MDD | Sharpe | Win rate | Trades |
|---|---|---|---|---|---|
| Walk-forward (out-of-sample) | -2.1% | -23.4% | -0.10 | 38.9% | 18 |
| Fixed SMA(20,100), with costs | -2.4% | -32.1% | -0.12 | 41.7% | 12 |
| Fixed SMA(20,100), zero costs | -2.1% | -30.7% | -0.09 | 41.7% | 12 |
| Hindsight-best SMA(10,100) [biased] | -1.4% | -34.9% | -0.05 | 26.7% | 15 |
| Buy & hold | -8.3% | -66.7% | -0.33 | - | 0 |

Reading guide: the **walk-forward** row is the honest estimate. The **hindsight-best** row picks parameters after seeing the whole test period, which is exactly the bias walk-forward removes. The zero-cost row shows how much fees and slippage eat.

## Walk-forward folds

| Fold | Train | Test | Chosen params | IS Sharpe | OOS Sharpe | OOS return | OOS MDD | Trades |
|---|---|---|---|---|---|---|---|---|
| 1 | 2000-01..2002-11 | 2002-11..2003-11 | SMA(40,50) | -0.26 | -0.68 | -9.9% | -19.0% | 4 |
| 2 | 2000-12..2003-11 | 2003-11..2004-10 | SMA(40,50) | -0.43 | 0.37 | 4.1% | -9.3% | 3 |
| 3 | 2001-12..2004-10 | 2004-11..2005-10 | SMA(10,100) | -0.22 | 0.13 | 0.8% | -15.5% | 3 |
| 4 | 2002-11..2005-10 | 2005-10..2006-10 | SMA(40,100) | 0.12 | 0.11 | 0.4% | -4.5% | 1 |
| 5 | 2003-11..2006-10 | 2006-10..2007-09 | SMA(40,50) | -0.10 | -0.40 | -2.9% | -8.0% | 3 |
| 6 | 2004-11..2007-09 | 2007-09..2008-09 | SMA(40,100) | 0.35 | -0.29 | -4.9% | -13.8% | 2 |
| 7 | 2005-10..2008-09 | 2008-09..2009-08 | SMA(10,150) | 0.23 | -0.04 | -1.7% | -19.0% | 2 |

## Figures

![Equity curve](equity_curve.png)

![Drawdown](drawdown.png)

![Walk-forward folds](walkforward_folds.png)

Regenerate with `python run_demo.py`.
