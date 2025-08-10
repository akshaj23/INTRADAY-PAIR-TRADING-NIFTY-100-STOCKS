"""
Create a minute-level return correlation matrix for the five indices
(Nifty 50, Energy, Consumption, Bank, India VIX).

Outputs
-------
1. returns_df  – DataFrame of % returns, indexed by common timestamps
2. corr_df     – Correlation matrix (and optional PNG heat-map)

Author: <your-name>
"""

import configparser
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # ships with matplotlib

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CORR_THRESHOLD = 0.90  # Only keep pairs with correlation >= 0.90

# --- Load symbols from config.ini ---
BASE_DIR = Path(__file__).resolve().parent.parent
cfg = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")
DATA_DIR = Path(cfg["PATHS"]["data_dir"])
BASE_SYM = cfg["SYMBOLS"]["base"]
PAIR_SYMS = cfg["SYMBOLS"]["pairs"].split(",")
VIX_SYM = cfg["SYMBOLS"].get("vix", "").strip() or None

symbols = [BASE_SYM] + PAIR_SYMS + ([VIX_SYM] if VIX_SYM else [])
paths = {}
for s in symbols:
    f1 = DATA_DIR / f"{s}_minute_data.csv"
    f2 = DATA_DIR / f"{s}_minute.csv"
    fp = f1 if f1.exists() else f2
    if not fp.exists():
        raise FileNotFoundError(f"Missing data for {s}: {f1} or {f2}")
    paths[s] = str(fp)

def align_and_compute_returns(df_dict: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Inner-join all price DataFrames on their datetime index and
    convert each column to minute-level percentage returns.
    """
    # Inner join on index (datetime); this keeps only common timestamps
    prices = pd.concat(df_dict.values(), axis=1, join="inner").sort_index()

    # Percentage change
    returns = prices.pct_change().dropna()

    return returns

# --- Load data for selected symbols ---
def load_and_prepare(file_path: str | Path, index_label: str) -> pd.DataFrame:
    """
    Load and prepare a single price series from a CSV file.
    """
    file_path = Path(file_path)
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.lower().str.strip()
    df["datetime"] = pd.to_datetime(df["date"], errors="coerce", utc=False)
    df = df.dropna(subset=["datetime", "close"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = (
        df[["datetime", "close"]]
        .set_index("datetime")
        .rename(columns={"close": index_label})
        .sort_index()
    )
    return df

# Load all required price series
data_frames = {lbl: load_and_prepare(p, lbl) for lbl, p in paths.items()}
returns_df = align_and_compute_returns(data_frames)


def correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Pearson correlations and optionally save a heat-map.
    Only keep pairs with correlation >= CORR_THRESHOLD.
    """
    corr = returns_df.corr()

    # Filter for high-correlation pairs (excluding self-correlation)
    pairs = []
    for i, col1 in enumerate(corr.columns):
        for j, col2 in enumerate(corr.columns):
            val = corr.loc[col1, col2]
            if i < j and isinstance(val, (int, float)) and val >= CORR_THRESHOLD:
                pairs.append((col1, col2, val))

    # Print or log the high-correlation pairs
    print("\nHigh-correlation pairs (threshold = {:.2f}):".format(CORR_THRESHOLD))
    for col1, col2, val in pairs:
        print(f"{col1} <-> {col2}: {val:.2f}")

    # Save the full correlation matrix as before
    corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    # ----- Heat-map plot --------------------------------------------------
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Correlation"},
    )
    plt.title("Minute-level Return Correlation Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_matrix.png", dpi=150)
    plt.close()

    return corr

# Run the analysis
if __name__ == "__main__":
    correlation_matrix(returns_df)
