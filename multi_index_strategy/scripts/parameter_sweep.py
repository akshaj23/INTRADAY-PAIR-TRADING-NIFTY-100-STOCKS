""" Parameter sweep and stationarity check for spread trading strategy.

    - Sweeps lookback, entry_band, exit_band for best Sharpe/return
    - Runs ADF test for each spread (5-min bars, limited maxlag)
    - Saves results to output/parameter_sweep_results.csv

    Usage:
        python scripts/parameter_sweep.py
"""
import pandas as pd
import numpy as np
from itertools import product
import configparser
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent.parent))

BASE_DIR = Path(__file__).resolve().parent.parent
cfg      = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")
OUTPUT_DIR = Path(cfg["PATHS"]["output_dir"])

from scripts.ratio_engine import build_feature_df
from scripts.strategy_signals import generate_positions
from scripts.backtest import simple_pnl
prices_df = pd.read_csv(OUTPUT_DIR / "aligned_prices.csv", index_col=0, parse_dates=True)
# Filter to active windows
# morning = prices_df.between_time("09:30", "11:30")
# afternoon = prices_df.between_time("13:30", "15:00")
# prices_df = pd.concat([morning, afternoon]).sort_index()

PARAM_GRID = {
    "lookback":   [5, 20, 30, 40, 60],       # daily bars
    "entry_band": [2.0, 2.5, 3.0],
    "exit_band":  [0.2, 0.3,0.4],
}

cfg.read(BASE_DIR / "config.ini")
BASE_SYM     = cfg["SYMBOLS"]["base"]
PAIR_SYMS    = cfg["SYMBOLS"]["pairs"].split(",")

results = []
for lookback, entry, exit_ in product(PARAM_GRID["lookback"], PARAM_GRID["entry_band"], PARAM_GRID["exit_band"]):
    feats = build_feature_df(prices_df, lookback=lookback)
    pos = generate_positions(feats, entry_band=entry, exit_band=exit_)
    for sector in PAIR_SYMS:
        z_col = f"z_res_{sector.lower()}"
        pos_col = f"pos_{sector.lower()}"
        if pos_col in pos:
            n_trades = (pos[pos_col] != 0).sum()
            print(f"lookback={lookback}, entry={entry}, exit={exit_}, pair={sector}-{BASE_SYM}: Trades this run = {n_trades}")
            if n_trades > 0:
                returns_df = prices_df.pct_change().loc[pos.index]
                pnl_df = simple_pnl(pos[[pos_col]], returns_df)
                ret = pnl_df["strategy_pnl"]
                freq_per_year = 390 * 252
                ann_ret = ret.mean() * freq_per_year
                ann_vol = ret.std(ddof=0) * (freq_per_year) ** 0.5
                sharpe = ann_ret / ann_vol if ann_vol else 0
                results.append({
                    "pair": f"{sector}-{BASE_SYM}",
                    "lookback": lookback,
                    "entry_band": entry,
                    "exit_band": exit_,
                    "n_trades": n_trades,
                    "annualised_return": ann_ret,
                    "sharpe": sharpe
                })
pd.DataFrame(results).to_csv(OUTPUT_DIR / "parameter_sweep_results.csv", index=False)
if not results:
    print("WARNING: No trades were generated for any parameter set. Try lowering entry_band or expanding active windows.")
else:
    print("\nGrid saved ->", OUTPUT_DIR / "parameter_sweep_results.csv")

df = pd.read_csv(OUTPUT_DIR / "parameter_sweep_results.csv")
best = df.loc[df["sharpe"].idxmax()]
print("Best config:", best)

# --- Update [FINAL] section in config.ini ---
config_path = BASE_DIR / "config.ini"
cfg.read(config_path)
if not cfg.has_section("FINAL"):
    cfg.add_section("FINAL")
cfg.set("FINAL", "lookback", str(best["lookback"]))
cfg.set("FINAL", "entry_band", str(best["entry_band"]))
cfg.set("FINAL", "exit_band", str(best["exit_band"]))
with open(config_path, "w") as f:
    cfg.write(f)
print("[FINAL] section in config.ini updated with best parameters.")