"""
Generate minute-level long/short position flags for three sector-vs-NIFTY 50
spreads, gated by a volatility regime filter.

Signal philosophy
-----------------
* Mean-reversion trigger: |z| > entry_band   (default ±1.0)
* Exit when            : |z| < exit_band    (default ±0.3)
* Trade **only** when  : vix_rel < vix_gate (default 1.1)
  – i.e., calm market; stay flat in high-vol regimes.

For each sector spread we output two columns:
    pos_<sector>    : +1 long sector / short NIFTY,
                      –1 short sector / long NIFTY,
                       0 flat
"""

import pandas as pd
import datetime
import numpy as np
import configparser
from pathlib import Path


def _core_logic(z_series: pd.Series,
                vix_rel: pd.Series,
                entry_band: float = 1.0,
                exit_band: float = 0.3,
                vix_gate: float = 1.1) -> pd.Series:
    """
    Create a position vector following the logic above, with position scaling and stop-loss/time-stop.
    """
    pos = pd.Series(0.0, index=z_series.index)
    holding_time = 0

    # ENTRY
    long_mask  = (z_series < -entry_band) & (vix_rel < vix_gate)
    short_mask = (z_series >  entry_band) & (vix_rel < vix_gate)
    # Position size scales with |z|/4, clipped to [0,1]
    pos[long_mask]  =  np.clip(abs(z_series[long_mask]) / 4, 0, 1)
    pos[short_mask] = -np.clip(abs(z_series[short_mask]) / 4, 0, 1)

    # EXIT – hold until |z| < exit_band  **OR** vix_rel breaches gate
    import pandas
    for i in range(1, len(pos)):
        # force-flat before closing auction
        ts = z_series.index[i]
        if isinstance(ts, (tuple, list, np.ndarray)):
            ts = ts[0]
        if not isinstance(ts, (pd.Timestamp, datetime.datetime)):
            ts = pandas.to_datetime(ts)
        if ts.time() >= datetime.time(15,14):
            pos.iat[i] = 0
            holding_time = 0
            continue
        if pos.iat[i - 1] != 0:
            holding_time += 1
            # Stop-loss: flatten if |z| > 4
            if abs(z_series.iat[i]) > 4 or holding_time > 390:
                pos.iat[i] = 0
                holding_time = 0
                continue
            # Stay in position if exit not hit and vix calm
            stay_long  = (pos.iat[i - 1] > 0) and (abs(z_series.iat[i]) > exit_band) and (vix_rel.iat[i] < vix_gate)
            stay_short = (pos.iat[i - 1] < 0) and (abs(z_series.iat[i]) > exit_band) and (vix_rel.iat[i] < vix_gate)
            # Scale position size by |z|/4
            if stay_long:
                pos.iat[i] = np.clip(abs(z_series.iat[i]) / 4, 0, 1)
            elif stay_short:
                pos.iat[i] = -np.clip(abs(z_series.iat[i]) / 4, 0, 1)
            else:
                pos.iat[i] = 0
                holding_time = 0
        else:
            holding_time = 0
    return pos


def generate_positions(feature_df: pd.DataFrame,
                       entry_band: float = 1.0,
                       exit_band: float = 0.3,
                       vix_gate: float = 1.1) -> pd.DataFrame:
    # read PAIR_SYMS from config
    BASE_DIR = Path(__file__).resolve().parent.parent
    cfg      = configparser.ConfigParser()
    cfg.read(BASE_DIR/"config.ini")
    PAIR_SYMS= cfg["SYMBOLS"]["pairs"].split(",")
    vix = feature_df.get("vix_rel", pd.Series(0, index=feature_df.index))
    out = pd.DataFrame(index=feature_df.index)
    for sym in PAIR_SYMS:
        col = f"z_res_{sym.lower()}"
        if col in feature_df:
            out[f"pos_{sym.lower()}"] = _core_logic(feature_df[col], vix, entry_band, exit_band, vix_gate)
    return out
