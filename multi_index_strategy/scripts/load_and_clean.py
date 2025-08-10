"""
Utility helpers to read the raw minute–level CSV files
and return uniform, time-indexed DataFrames that the
rest of the project can consume.

Each raw file is expected to have the columns:
    date, open, high, low, close, volume
where `date` is a string like "2015-01-09 09:15:00".

Author: <your-name>
"""

import pandas as pd
from pathlib import Path


def load_and_prepare(file_path: str | Path, index_label: str) -> pd.DataFrame:
    """
    Read a CSV, convert its `date` column to pandas-datetime, set it
    as the index, keep only the `close` price and rename that column
    to `index_label`.

    Parameters
    ----------
    file_path : str | Path
        Path to the CSV file.
    index_label : str
        Name you want the resulting 'close' column to carry
        (e.g., 'NIFTY_50', 'NIFTY_ENERGY').

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame indexed by datetime with ONE column
        named `index_label`.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found")

    # ---- Load -------------------------------------------------------------
    df = pd.read_csv(file_path)

    # ---- Basic validation -------------------------------------------------
    expected_cols = {"date", "close"}
    if not expected_cols.issubset({c.lower() for c in df.columns}):
        raise ValueError(
            f"{file_path.name} must contain at least {expected_cols} columns."
        )

    # ---- Standardise column names & types --------------------------------
    df.columns = df.columns.str.lower().str.strip()

    # Convert the datetime column
    df["datetime"] = pd.to_datetime(df["date"], errors="coerce", utc=False)

    # Remove rows with invalid timestamps or prices
    df = df.dropna(subset=["datetime", "close"])

    # Ensure numeric
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    # Keep only needed info and rename
    df = (
        df[["datetime", "close"]]
        .set_index("datetime")
        .rename(columns={"close": index_label})
        .sort_index()
    )

    return df
