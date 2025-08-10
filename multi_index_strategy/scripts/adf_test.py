#!/usr/bin/env python3
"""
ADF Stationarity Test for each residual series.

Reads:
    output/aligned_prices.csv

Computes residuals for each cointegrated pair (via ratio_engine.build_residuals),
then runs ADF on 5‑min bars of each residual.

Prints:
    ADF p-values.
"""

import sys
import numpy as np
import pandas as pd
import configparser
from pathlib import Path
from statsmodels.tsa.stattools import adfuller

sys.path.append(str(Path(__file__).resolve().parent.parent))
from scripts.ratio_engine import build_residuals

# ── Load config ────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
cfg           = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")

DATA_DIR      = BASE_DIR / cfg["PATHS"]["data_dir"]
OUTPUT_DIR    = Path(cfg["PATHS"]["output_dir"])

BASE_SYMBOL   = cfg["SYMBOLS"]["base"]
PAIR_SYMBOLS  = cfg["SYMBOLS"]["pairs"].split(",")

# ── Load aligned prices ───────────────────────────────────────────────────
aligned = pd.read_csv(
    OUTPUT_DIR / "aligned_prices.csv",
    index_col=0, parse_dates=True
)

# ── Compute residuals once ────────────────────────────────────────────────
resid_df = build_residuals(aligned)

print("=== ADF Stationarity Test (5-min bars) ===")
for sym in PAIR_SYMBOLS:
    col = f"res_{sym.lower()}"
    series = resid_df[col].resample("5min").last().dropna()
    pval   = adfuller(series, maxlag=20, autolag="AIC")[1]
    print(f"{col:<15} ADF p-value = {pval:.4f}")
    if pval > 0.05:
        print(f"  WARNING: {col} may not be stationary.") 