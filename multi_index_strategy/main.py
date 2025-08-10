import configparser
import os
from pathlib import Path
import pandas as pd
from scripts.load_and_clean import load_and_prepare
from scripts.ratio_engine import build_feature_df  # type: ignore
from scripts.strategy_signals import generate_positions
from scripts.backtest import simple_pnl

# load symbols & paths from config
BASE_DIR   = Path(__file__).resolve().parent.parent
cfg        = configparser.ConfigParser()
config_path = BASE_DIR / "config.ini"
if not config_path.exists():
    # Try relative to project root
    config_path = BASE_DIR / "multi_index_strategy" / "config.ini"
print("Reading config from:", config_path)
print("Config file exists:", config_path.exists())
with open(config_path, "r", encoding="utf-8") as f:
    print("First 100 chars of config.ini:", repr(f.read(100)))
cfg.read(config_path)
print("Config sections found:", cfg.sections())

DATA_DIR   = BASE_DIR / cfg["PATHS"]["data_dir"]
OUT_DIR    = BASE_DIR / cfg["PATHS"]["output_dir"]

BASE_SYM   = cfg["SYMBOLS"]["base"]
PAIR_SYMS  = cfg["SYMBOLS"]["pairs"].split(",")
VIX_SYM    = cfg["SYMBOLS"].get("vix","").strip() or None

os.makedirs(OUT_DIR, exist_ok=True)

# ---- 1. Load price series ------------------------------------------------
symbols = [BASE_SYM] + PAIR_SYMS + ([VIX_SYM] if VIX_SYM else [])
paths   = {}
for s in symbols:
    f1 = DATA_DIR / f"{s}_minute_data.csv"
    f2 = DATA_DIR / f"{s}_minute.csv"
    fp = f1 if f1.exists() else f2
    if not fp.exists():
        raise FileNotFoundError(f"Missing data for {s}: {f1} or {f2}")
    paths[s] = str(fp)
prices = {lbl: load_and_prepare(p, lbl) for lbl, p in paths.items()}
prices_df = pd.concat(prices.values(), axis=1, join="inner").sort_index()
prices_df.to_csv(OUT_DIR / "aligned_prices.csv")  # Save for parameter sweep

# Read final parameters from config
final_lookback = int(cfg["FINAL"].get("lookback", "60"))
final_entry_band = float(cfg["FINAL"].get("entry_band", "1.0"))
final_exit_band = float(cfg["FINAL"].get("exit_band", "0.3"))

# ---- 2. Build residual z-scores & features --------------------------------
features = build_feature_df(prices_df, lookback=final_lookback)
features.to_csv(OUT_DIR / "features_minute.csv")

# ---- 3. Generate minute-level positions -----------------------------------
positions = generate_positions(features, entry_band=final_entry_band, exit_band=final_exit_band)
positions.to_csv(OUT_DIR / "signals.csv")
print(f"Signals written to {OUT_DIR / 'signals.csv'}")

# ---- 4. Very simple P&L back-test -----------------------------------------
returns = prices_df.pct_change().loc[positions.index]
pnl = simple_pnl(positions, returns).cumsum()
pnl.to_csv(OUT_DIR / "cum_pnl.csv")
print(f"Cumulative P&L saved to {OUT_DIR / 'cum_pnl.csv'}")
