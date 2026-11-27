# PaperTuner Backtest Demo

**How we check a trading backtest before anyone trusts it.**

> This is a demo with synthetic data. Not investment advice. No performance guarantee.

This repository is a small, readable example of the verification process
PaperTuner applies when building or auditing a backtest. The strategy is a
textbook moving-average crossover on purpose: the point is the *method*, not
the strategy.

## What it shows

| Check | Where | Why it matters |
|---|---|---|
| No look-ahead | `src/papertuner_bt/engine.py` | The strategy receives only bars up to "now". A signal from bar *t*'s close is filled at bar *t+1*'s open. |
| Realistic costs | `BacktestConfig` | Every fill pays a fee (default 5 bps/side) and slippage (default 5 bps). |
| Walk-forward validation | `src/papertuner_bt/walkforward.py` | Parameters are chosen on 3 years of training data, then run on the next, unseen year. Rolling. |
| Honest comparison | `reports/report.md` | Out-of-sample result is shown next to the hindsight-optimised (biased) result, zero-cost result and buy & hold. |
| Standard metrics | `src/papertuner_bt/metrics.py` | CAGR, max drawdown, Sharpe, win rate, number of trades. |
| Unit tests | `tests/` | Look-ahead tests (incl. "change the future, the past must not change") and exact fee/slippage arithmetic. |
| Synthetic data only | `data/generate_synthetic.py` | Geometric Brownian motion with a fixed seed. No real market data is included. |

## Quick start

```bash
python -m pip install numpy pandas matplotlib pytest
python -m pytest            # 11 tests
python run_demo.py          # writes reports/*.png and reports/report.md
python data/generate_synthetic.py   # optional: dump the synthetic prices to CSV
```

Python 3.10+.

## Example output

Seed 42 was fixed before running and was not chosen to make the result look
good. On this synthetic path buy & hold loses about 45% over the test window and the crossover
strategy loses money too; it just loses less, with a smaller drawdown.
That is a normal, honest backtest outcome.

![Equity curve](reports/equity_curve.png)

![Drawdown](reports/drawdown.png)

![Walk-forward folds](reports/walkforward_folds.png)

The fold chart is the important one: in-sample (grey) and out-of-sample
(blue) Sharpe often disagree, even in sign. A single optimised backtest number
would hide that. Full numbers are in [reports/report.md](reports/report.md).

## Project layout

```
src/papertuner_bt/
  engine.py        event-driven engine (next-bar fills, fees, slippage)
  strategy.py      SMA crossover example
  walkforward.py   rolling train/test validation
  metrics.py       CAGR, MDD, Sharpe, win rate, trades
data/generate_synthetic.py   GBM price generator (seeded)
tests/test_engine.py         look-ahead and cost tests
run_demo.py                  end-to-end run -> reports/
```

## Contact

Need a backtest built, reviewed or converted to a bot?

- Kmong: https://kmong.com/gig/779462
- Upwork: `https://www.upwork.com/freelancers/~015df1298c55b4187e`

## License

MIT. See [LICENSE](LICENSE).

---

## 한국어 요약

**백테스트 결과를 믿기 전에 무엇을 확인하는지 보여 주는 데모입니다.**

> 합성 데이터로 만든 데모입니다. 투자 권유가 아니며 수익을 보장하지 않습니다.

- **미래참조 방지**: 전략은 현재 봉까지만 봅니다. t봉 종가로 낸 신호는 t+1봉 시가에 체결됩니다. "미래 가격을 바꿔도 과거 결과가 그대로인지" 테스트로 확인합니다.
- **비용 반영**: 매 체결마다 수수료(기본 편도 0.05%)와 슬리피지(기본 0.05%)를 뺍니다. 계산이 정확한지 단위 테스트로 검증합니다.
- **워크포워드 검증**: 3년으로 파라미터를 고르고 보지 않은 다음 1년에 적용하는 과정을 굴려 가며 반복합니다. 사후 최적화 결과(편향)와 나란히 보여 줍니다.
- **지표**: CAGR, 최대낙폭(MDD), 샤프지수, 승률, 거래 수.
- **데이터**: 기하 브라운 운동(GBM)으로 만든 합성 가격만 씁니다. 실제 시세는 들어 있지 않습니다.
- **실행**: `python -m pytest` 다음 `python run_demo.py`를 실행하면 `reports/`에 그림 3장과 report.md가 생깁니다.

문의: 크몽 https://kmong.com/gig/779462 · Upwork `https://www.upwork.com/freelancers/~015df1298c55b4187e`
