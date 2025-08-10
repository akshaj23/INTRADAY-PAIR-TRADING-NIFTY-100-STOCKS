#!/usr/bin/env python3
"""
Walk-forward (rolling out-of-sample) backtest for pair trading strategy.
- Splits data into rolling train/test windows
- Fits parameters on train, applies to test
- Aggregates performance across all windows
- Saves summary stats and plots to output/plots/
"""
import pandas as pd
import numpy as np
import configparser
from pathlib import Path
import matplotlib.pyplot as plt
import sys
import sys
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from ratio_engine import build_feature_df
from scripts.strategy_signals import generate_positions
from scripts.backtest import simple_pnl

# --- Config and paths ---
BASE_DIR = Path(__file__).resolve().parent.parent
cfg = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")
OUTPUT_DIR = Path(cfg["PATHS"]["output_dir"])
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
BASE_SYM = cfg["SYMBOLS"]["base"]
PAIR_SYMS = cfg["SYMBOLS"]["pairs"].split(",")

# --- Parameters ---
train_days = 60   # days in each training window
test_days = 20    # days in each test window
lookback = int(cfg["FINAL"].get("lookback", "60"))
entry_band = float(cfg["FINAL"].get("entry_band", "1.0"))
exit_band = float(cfg["FINAL"].get("exit_band", "0.3"))

# --- Load data ---
prices_df = pd.read_csv(OUTPUT_DIR / "aligned_prices.csv", index_col=0, parse_dates=True)
returns_df = prices_df.pct_change().dropna()

# --- Walk-forward loop ---
results = []
all_pnl = []
dates = pd.to_datetime(prices_df.index).normalize().unique()
window_starts = range(0, len(dates) - train_days - test_days + 1, test_days)

for start in window_starts:
    train_start = dates[start]
    train_end = dates[start + train_days - 1]
    test_start = dates[start + train_days]
    test_end = dates[start + train_days + test_days - 1]

    train_idx = (prices_df.index >= train_start) & (prices_df.index <= train_end)
    test_idx_prices = (prices_df.index >= test_start) & (prices_df.index <= test_end)
    test_prices = prices_df.loc[test_idx_prices]

    test_idx_returns = (returns_df.index >= test_start) & (returns_df.index <= test_end)
    test_returns = returns_df.loc[test_idx_returns]

    train_idx_prices = (prices_df.index >= train_start) & (prices_df.index <= train_end)
    train_prices = prices_df.loc[train_idx_prices]

    train_idx_returns = (returns_df.index >= train_start) & (returns_df.index <= train_end)
    train_returns = returns_df.loc[train_idx_returns]

    # Fit on train (could optimize params here; for now, use FINAL params)
    feats_train = build_feature_df(train_prices, lookback=lookback)
    # Apply to test
    feats_test = build_feature_df(test_prices, lookback=lookback)
    pos_test = generate_positions(feats_test, entry_band=entry_band, exit_band=exit_band)
    pnl_test = simple_pnl(pos_test, test_returns).cumsum()
    all_pnl.append(pnl_test)
    # Collect stats
    if not pnl_test.empty:
        ret = pnl_test["strategy_pnl"].diff().fillna(0.0)
        ann_ret = ret.mean() * 390 * 252
        ann_vol = ret.std(ddof=0) * np.sqrt(390 * 252)
        sharpe = ann_ret / ann_vol if ann_vol else 0
        mdd = (pnl_test["strategy_pnl"] / pnl_test["strategy_pnl"].cummax() - 1).min()
        results.append({
            "train_start": train_start,
            "test_start": test_start,
            "ann_return": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": mdd
        })

# --- Aggregate and plot ---
if all_pnl:
    pnl_concat = pd.concat(all_pnl).sort_index()
    plt.figure(figsize=(10, 4))
    plt.plot(pnl_concat.index, pnl_concat["strategy_pnl"] * 100)
    plt.title("Walk-Forward Cumulative P&L (%)")
    plt.xlabel("Time")
    plt.ylabel("Cumulative Return (%)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "walk_forward_cum_pnl.png")
    plt.close()

    # Drawdown
    dd = (pnl_concat["strategy_pnl"] / pnl_concat["strategy_pnl"].cummax() - 1)
    plt.figure(figsize=(10, 4))
    plt.plot(dd.index, dd * 100)
    plt.title("Walk-Forward Drawdown (%)")
    plt.xlabel("Time")
    plt.ylabel("Drawdown (%)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "walk_forward_drawdown.png")
    plt.close()

    # Save stats
    pd.DataFrame(results).to_csv(OUTPUT_DIR / "walk_forward_stats.csv", index=False)
    print(f"Walk-forward stats saved to {OUTPUT_DIR / 'walk_forward_stats.csv'}")
    print(f"Plots saved to {PLOTS_DIR}")
else:
    print("No walk-forward results to report.") 