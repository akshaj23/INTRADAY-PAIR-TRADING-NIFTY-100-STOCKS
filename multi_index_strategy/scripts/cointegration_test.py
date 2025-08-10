#!/usr/bin/env python3
"""
Cointegration test of each PAIR_SYMBOL against BASE_SYMBOL
on 5-minute and daily bars.

Writes:
    <output_dir>/cointegration_results.csv
"""

from pathlib import Path
import configparser
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

# ---------------- path helpers ----------------
def norm_path(base: Path, p: str, default: str) -> Path:
    """Return absolute path. If p is relative, join to base.
       Also strip a duplicated project folder if user wrote 'multi_index_strategy/output' etc."""
    if not p:
        p = default
    q = Path(p)
    if q.is_absolute():
        return q
    # remove leading base.name if user duplicated it
    parts = q.parts
    if parts and parts[0] == base.name:
        q = Path(*parts[1:])
    return base / q

# ---------------- config ----------------------
BASE_DIR = Path(__file__).resolve().parent.parent
cfg = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")

DATA_DIR   = norm_path(BASE_DIR, cfg.get("PATHS", "data_dir",   fallback="data"),   "data")
OUTPUT_DIR = norm_path(BASE_DIR, cfg.get("PATHS", "output_dir", fallback="output"), "output")

BASE_SYMBOL  = cfg["SYMBOLS"]["base"]
PAIR_SYMBOLS = [s.strip() for s in cfg["SYMBOLS"]["pairs"].split(",")]
TOP_N        = 20

# ---------------- load aligned prices ----------
# try main path, then a plain fallback
aligned_path = OUTPUT_DIR / "aligned_prices.csv"
if not aligned_path.exists():
    alt = BASE_DIR / "output" / "aligned_prices.csv"
    if alt.exists():
        aligned_path = alt
    else:
        raise FileNotFoundError(f"aligned_prices.csv not found in {OUTPUT_DIR} or {alt.parent}")

aligned = pd.read_csv(aligned_path, index_col=0, parse_dates=True)

# ---------------- resample ---------------------
aligned_5m  = aligned.resample("5min").last().dropna()
aligned_dly = aligned.resample("1D").last().dropna()

print("5-min shape :", aligned_5m.shape)
print("Daily shape :", aligned_dly.shape)

# ---------------- tests ------------------------
records = []
print("\n=== Cointegration Tests ===")
for sym in PAIR_SYMBOLS:
    y5, x5 = np.log(aligned_5m[sym]), np.log(aligned_5m[BASE_SYMBOL])
    p5     = coint(y5, x5, autolag="AIC")[1]

    yd, xd = np.log(aligned_dly[sym]), np.log(aligned_dly[BASE_SYMBOL])
    pdly   = coint(yd, xd, autolag="AIC")[1]

    records.append({"symbol": sym, "pval_5min": p5, "pval_daily": pdly})

res_df = pd.DataFrame(records).sort_values("pval_5min")
out_path = OUTPUT_DIR / "cointegration_results.csv"
res_df.to_csv(out_path, index=False)
print("Results saved ->", out_path)

print(f"\nTop {TOP_N} pairs by 5-min p-value:")
for _, row in res_df.head(TOP_N).iterrows():
    print(f"  {row['symbol']:<12} p(5m)={row['pval_5min']:.4f}  p(daily)={row['pval_daily']:.4f}")
