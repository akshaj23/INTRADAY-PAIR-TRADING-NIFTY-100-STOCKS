#!/usr/bin/env python3
"""
Comprehensive pair trading analysis plots:
- Price series of both stocks
- Spread (residual) series
- Z-score of the spread
- Trading signals (long/short/flat) over time
- Cumulative P&L
- Drawdown curve
- Histogram of spread

All plots are saved to output/plots/.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import configparser
from pathlib import Path

# --- Load config ---
BASE_DIR = Path(__file__).resolve().parent.parent
cfg = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")
DATA_DIR = Path(cfg["PATHS"]["data_dir"])
OUTPUT_DIR = Path(cfg["PATHS"]["output_dir"])
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
BASE_SYM = cfg["SYMBOLS"]["base"]
PAIR_SYMS = cfg["SYMBOLS"]["pairs"].split(",")

# --- Load data ---
prices_df = pd.read_csv(OUTPUT_DIR / "aligned_prices.csv", index_col=0, parse_dates=True)
features = pd.read_csv(OUTPUT_DIR / "features_minute.csv", index_col=0, parse_dates=True)
signals = pd.read_csv(OUTPUT_DIR / "signals.csv", index_col=0, parse_dates=True)
pnl = pd.read_csv(OUTPUT_DIR / "cum_pnl.csv", index_col=0, parse_dates=True)

# --- 1. Price series plot ---
plt.figure(figsize=(10, 4))
for sym in [BASE_SYM] + PAIR_SYMS:
    plt.plot(prices_df.index, prices_df[sym], label=sym)
plt.title(f"Price Series: {BASE_SYM} & {'/'.join(PAIR_SYMS)}")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "price_series.png")
plt.close()

# --- 2. Spread (residual) plot ---
for sym in PAIR_SYMS:
    spread_col = f"res_{sym.lower()}"
    if spread_col in features:
        plt.figure(figsize=(10, 4))
        plt.plot(features.index, features[spread_col], label=f"Spread: {sym}")
        plt.title(f"Spread (Residual) Series: {sym} vs {BASE_SYM}")
        plt.xlabel("Time")
        plt.ylabel("Spread")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"spread_{sym.lower()}.png")
        plt.close()

# --- 3. Z-score plot ---
for sym in PAIR_SYMS:
    z_col = f"z_res_{sym.lower()}"
    if z_col in features:
        plt.figure(figsize=(10, 4))
        plt.plot(features.index, features[z_col], label=f"Z-score: {sym}")
        plt.axhline(0, color='black', linestyle='--', linewidth=1)
        plt.title(f"Z-score of Spread: {sym} vs {BASE_SYM}")
        plt.xlabel("Time")
        plt.ylabel("Z-score")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"zscore_{sym.lower()}.png")
        plt.close()

# --- 4. Trading signals plot ---
for sym in PAIR_SYMS:
    pos_col = f"pos_{sym.lower()}"
    if pos_col in signals:
        plt.figure(figsize=(10, 3))
        plt.plot(signals.index, signals[pos_col], label=f"Position: {sym}")
        plt.title(f"Trading Signals: {sym}")
        plt.xlabel("Time")
        plt.ylabel("Position")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"signals_{sym.lower()}.png")
        plt.close()

# --- 5. Cumulative P&L plot ---
plt.figure(figsize=(10, 4))
plt.plot(pnl.index, pnl["strategy_pnl"] * 100)
plt.title("Cumulative P&L (%)")
plt.xlabel("Time")
plt.ylabel("Cumulative Return (%)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "cum_pnl.png")
plt.close()

# --- 6. Drawdown plot ---
def compute_drawdown(series):
    return (series / series.cummax()) - 1.0

dd = compute_drawdown(pnl["strategy_pnl"])
plt.figure(figsize=(10, 4))
plt.plot(dd.index, dd * 100)
plt.title("Drawdown (%)")
plt.xlabel("Time")
plt.ylabel("Drawdown (%)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "drawdown.png")
plt.close()

# --- 7. Histogram of spread ---
for sym in PAIR_SYMS:
    spread_col = f"res_{sym.lower()}"
    if spread_col in features:
        plt.figure(figsize=(7, 4))
        plt.hist(features[spread_col].dropna(), bins=50, alpha=0.7)
        plt.title(f"Histogram of Spread: {sym}")
        plt.xlabel("Spread")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"hist_spread_{sym.lower()}.png")
        plt.close()

print(f"All plots saved to {PLOTS_DIR}") 