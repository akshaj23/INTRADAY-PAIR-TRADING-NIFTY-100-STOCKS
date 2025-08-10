import pandas as pd
import configparser
from pathlib import Path

def simple_pnl(positions: pd.DataFrame,
               returns: pd.DataFrame) -> pd.DataFrame:
    # read BASE_SYM and PAIR_SYMS from config
    BASE_DIR = Path(__file__).resolve().parent.parent
    cfg      = configparser.ConfigParser()
    cfg.read(BASE_DIR/"config.ini")
    BASE_SYM = cfg["SYMBOLS"]["base"]
    PAIR_SYMS= cfg["SYMBOLS"]["pairs"].split(",")
    r_base   = returns[BASE_SYM]
    r_sector = {
        f"pos_{sym.lower()}": returns.get(sym, 0)
        for sym in PAIR_SYMS
    }
    pnl = pd.Series(0.0, index=returns.index)
    for col, r_sec in r_sector.items():
        if col in positions and r_sec is not None:
            leg = positions[col]
            pnl += leg * (r_sec - r_base) / 2  # percent of capital
    return pnl.to_frame("strategy_pnl")
