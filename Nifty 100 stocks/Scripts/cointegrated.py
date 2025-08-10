#!/usr/bin/env python3
# pyright: reportAttributeAccessIssue=false, reportAssignmentType=false, reportArgumentType=false
"""
Engle–Granger cointegration test on ALL pairs with 5‑minute bars.

Outputs in output_dir:
    all_cointegrated_pairs.csv   (every pair with valid p-value)
    top_cointegrated_pairs.csv   (lowest p-values, top_n)
"""

from __future__ import annotations
import itertools
import time
from pathlib import Path
import configparser

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm
from statsmodels.tsa.stattools import adfuller

# -------- config helpers --------
def _get(cfg: configparser.ConfigParser, sect: str, key: str, fb: str) -> str:
    return cfg.get(sect, key, fallback=fb) if cfg.has_section(sect) else fb

def _getint(cfg: configparser.ConfigParser, sect: str, key: str, fb: int) -> int:
    return cfg.getint(sect, key, fallback=fb) if cfg.has_section(sect) else fb

# -------- load config -----------
BASE_DIR = Path(__file__).resolve().parent.parent
cfg = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")

DATA_DIR   = BASE_DIR / _get(cfg, "PATHS", "data_dir",   "data")
OUTPUT_DIR = BASE_DIR / _get(cfg, "PATHS", "output_dir", "scripts_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_N  = _getint(cfg, "SCREENING", "top_n",  20)
MAXLAG = _getint(cfg, "SCREENING", "maxlag", 5)

# -------- load prices & 5-min resample --------
series: list[pd.DataFrame] = []
for csv in DATA_DIR.glob("*.csv"):
    df = pd.read_csv(csv, parse_dates=["date"], usecols=["date", "close"])
    if df.empty:
        continue
    sym = csv.stem
    series.append(df.rename(columns={"close": sym}).set_index("date"))

if not series:
    raise SystemExit(f"No CSVs in {DATA_DIR}")

prices_min = pd.concat(series, axis=1, join="inner").sort_index()
prices_5m  = prices_min.resample("5min").last().dropna()

symbols = prices_5m.columns.tolist()
print(f"Loaded {len(symbols)} symbols, {len(prices_5m)} rows (5-minute)")

# -------- vectorised beta (cov/var) --------
logp   = np.log(prices_5m)
logp_c = logp - logp.mean()

cov = np.cov(logp_c.values.T, bias=True)
var = np.diag(cov)
idx = {s: i for i, s in enumerate(symbols)}

def adf_on_resid(sym_y: str, sym_x: str):
    """Return tuple(sym_y, sym_x, pvalue). NaN pvalue if cannot compute."""
    i, j = idx[sym_y], idx[sym_x]
    beta = cov[i, j] / var[j] if var[j] else np.nan
    if np.isnan(beta):
        return sym_y, sym_x, np.nan
    resid_series = pd.Series(logp[sym_y] - beta * logp[sym_x], index=logp.index)
    vals = resid_series.values.astype(float)
    vals = vals[~np.isnan(vals)]
    if vals.size <= MAXLAG + 2:
        return sym_y, sym_x, np.nan
    pval = adfuller(vals, maxlag=MAXLAG, autolag="AIC")[1]
    return sym_y, sym_x, pval

# -------- parallel loop with progress --------
pairs = list(itertools.combinations(symbols, 2))
total = len(pairs)
log_every = max(500, total // 10)

def _wrap(pair):
    _wrap.count += 1
    if _wrap.count % log_every == 0:
        pct = 100 * _wrap.count / total
        print(f"Progress {_wrap.count}/{total} ({pct:4.1f}%)")
    return adf_on_resid(*pair)
_wrap.count = 0

start = time.time()
results = Parallel(n_jobs=-1, batch_size=32)(
    delayed(_wrap)(p) for p in tqdm(pairs, desc="Cointegration (5-min)")
)
elapsed = time.time() - start
print(f"All pairs tested in {elapsed:.1f} seconds")

# -------- save everything --------
full_df = pd.DataFrame(results, columns=["sym1", "sym2", "p_value"])
full_df = full_df.dropna(subset=["p_value"])
full_df = full_df.sort_values("p_value")

full_df.to_csv(OUTPUT_DIR / "all_cointegrated_pairs.csv", index=False)

top_df = full_df.head(TOP_N)
top_df.to_csv(OUTPUT_DIR / "top_cointegrated_pairs.csv", index=False)

print(f"\nTop {TOP_N} cointegrated pairs (5-min p-value):")
for _, r in top_df.iterrows():
    print(f"  {r['sym1']} & {r['sym2']}  p={r['p_value']:.4g}")

print("Saved ->", OUTPUT_DIR / "top_cointegrated_pairs.csv")
print("Saved ->", OUTPUT_DIR / "all_cointegrated_pairs.csv")
