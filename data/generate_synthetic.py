"""Generate SYNTHETIC daily OHLC prices with geometric Brownian motion.

No real market data is used anywhere in this repository.
The seed is fixed, so every run produces the same series.

    python data/generate_synthetic.py            # writes data/synthetic_prices.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def make_gbm_ohlc(
    n_bars: int = 252 * 10,
    s0: float = 100.0,
    mu: float = 0.06,
    sigma: float = 0.20,
    seed: int = 42,
    start: str = "2000-01-03",
) -> pd.DataFrame:
    """Daily GBM closes, with opens and intraday ranges derived from the same RNG."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252
    shocks = rng.standard_normal(n_bars)
    log_ret = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    close = s0 * np.exp(np.cumsum(log_ret))

    prev_close = np.concatenate([[s0], close[:-1]])
    gap = rng.normal(0.0, 0.25 * sigma * np.sqrt(dt), n_bars)  # overnight gap
    open_ = prev_close * np.exp(gap)
    span = np.abs(rng.normal(0.0, 0.5 * sigma * np.sqrt(dt), n_bars))
    high = np.maximum(open_, close) * np.exp(span)
    low = np.minimum(open_, close) * np.exp(-span)

    index = pd.bdate_range(start=start, periods=n_bars, name="date")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close}, index=index
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bars", type=int, default=252 * 10)
    ap.add_argument("--out", default=str(Path(__file__).with_name("synthetic_prices.csv")))
    args = ap.parse_args()
    df = make_gbm_ohlc(n_bars=args.bars, seed=args.seed)
    df.to_csv(args.out, float_format="%.4f")
    print(f"wrote {len(df)} synthetic bars -> {args.out}")


if __name__ == "__main__":
    main()
