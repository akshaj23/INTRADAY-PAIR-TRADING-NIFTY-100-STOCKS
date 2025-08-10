"""
Create log-price spreads, rolling z-scores, and a volatility-regime
indicator (VIX relative to its 1-hour mean).

Assumes an already aligned DataFrame `prices` whose columns are:
    NIFTY_50, NIFTY_ENERGY, NIFTY_CONSUMPTION, NIFTY_BANK, INDIA_VIX
All indexed by minute timestamps.

Author: <your-name>
"""

import numpy as np
import pandas as pd
import configparser
from pathlib import Path

# read symbols from config
BASE_DIR     = Path(__file__).resolve().parent.parent
cfg          = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")
BASE_SYM     = cfg["SYMBOLS"]["base"]
PAIR_SYMS    = cfg["SYMBOLS"]["pairs"].split(",")

def _rolling_z(series: pd.Series, lookback: int = 60) -> pd.Series:
    mean = series.rolling(lookback).mean()
    std = series.rolling(lookback).std()
    return (series - mean) / std

def rolling_beta(log_x: pd.Series, log_y: pd.Series, window: int = 390) -> pd.Series:
    cov_xy = (log_x * log_y).rolling(window).mean() - log_x.rolling(window).mean() * log_y.rolling(window).mean()
    var_y  = (log_y ** 2).rolling(window).mean() - log_y.rolling(window).mean() ** 2
    return cov_xy / var_y

def daily_z(series: pd.Series, lookback: int = 20) -> pd.Series:
    daily = series.resample("1D").last().ffill()
    z_day = (daily - daily.rolling(lookback).mean()) / daily.rolling(lookback).std()
    return z_day.reindex_like(series, method="ffill")

def build_residuals(price_df: pd.DataFrame) -> pd.DataFrame:
    df         = price_df.copy()
    log_base   = pd.Series(np.log(df[BASE_SYM].astype(float)), index=df.index)
    for sym in PAIR_SYMS:
        col = sym
        log_sym = pd.Series(np.log(df[col].astype(float)), index=df.index)
        beta = rolling_beta(log_base, log_sym)
        df[f"res_{sym.lower()}"] = log_sym - beta * log_base
    return df

def build_feature_df(price_df: pd.DataFrame, lookback: int = 60) -> pd.DataFrame:
    df = price_df.copy()
    residuals = build_residuals(df)
    for sym in PAIR_SYMS:
        df[f"z_res_{sym.lower()}"] = daily_z(residuals[f"res_{sym.lower()}"] , lookback)
    if "INDIA_VIX" in df:
        df["vix_rel"] = df["INDIA_VIX"] / df["INDIA_VIX"].rolling(lookback).mean()
        vix_col = ["vix_rel"]
    else:
        vix_col = []
    feature_cols = [f"z_res_{sym.lower()}" for sym in PAIR_SYMS] + vix_col
    return df[feature_cols].dropna()
