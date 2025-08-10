#!/usr/bin/env python3
"""
Find top‑N most highly correlated stock pairs (by minute returns)
among all CSVs in ../data/.

Writes (in output_dir):
    correlation_matrix.csv
    all_correlated_pairs.csv
    top_correlated_pairs.csv
"""
import itertools
import configparser
from pathlib import Path
import pandas as pd

# ─── Read config ──────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
cfg        = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")

DATA_DIR   = BASE_DIR / cfg["PATHS"]["data_dir"]
OUTPUT_DIR = BASE_DIR / cfg["PATHS"]["output_dir"]
OUTPUT_DIR.mkdir(exist_ok=True)

TOP_N      = int(cfg["SCREENING"]["top_n"])

# ─── Load & align prices ───────────────────────────────────────────────────
series = []
for csv in DATA_DIR.glob("*.csv"):
    df = pd.read_csv(csv, parse_dates=["date"], usecols=["date", "close"])
    if df.empty:
        continue
    ticker = csv.stem
    df = df.rename(columns={"close": ticker}).set_index("date")
    series.append(df)

if not series:
    raise SystemExit(f"No CSVs in {DATA_DIR}")

prices = pd.concat(series, axis=1, join="inner").sort_index()

# ─── Compute returns & correlation ────────────────────────────────────────
returns  = prices.pct_change().dropna()
corr_mat = returns.corr()
corr_mat.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

# all pair list
pairs = [
    (a, b, corr_mat.at[a, b])
    for a, b in itertools.combinations(corr_mat.columns, 2)
]
# save full list
pd.DataFrame(pairs, columns=["sym1", "sym2", "corr"]) \
  .to_csv(OUTPUT_DIR / "all_correlated_pairs.csv", index=False)

# top-N by absolute corr
pairs.sort(key=lambda x: abs(x[2]), reverse=True)
top_pairs = pairs[:TOP_N]

print(f"\nTop {TOP_N} correlated pairs:")
for a, b, c in top_pairs:
    print(f"  {a} & {b}: corr = {c:.4f}")

pd.DataFrame(top_pairs, columns=["sym1", "sym2", "corr"]) \
  .to_csv(OUTPUT_DIR / "top_correlated_pairs.csv", index=False)

print(f"\nSaved correlation_matrix.csv, all_correlated_pairs.csv, top_correlated_pairs.csv -> {OUTPUT_DIR}")
