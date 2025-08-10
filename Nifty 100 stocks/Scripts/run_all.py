#!/usr/bin/env python3
"""
Run correlation.py and cointegrated.py, then merge & rank pairs using BOTH
correlation and cointegration p-value.

Outputs in output_dir:
    top_best_pairs.csv  (ranked by weighted score)
"""

from __future__ import annotations
import subprocess
import sys
from pathlib import Path
import configparser
import pandas as pd

# ---------- tiny helpers to avoid Pylance complaints ----------
def _get(cfg: configparser.ConfigParser, sect: str, key: str, fb: str) -> str:
    return cfg.get(sect, key, fallback=fb) if cfg.has_section(sect) else fb

def _getint(cfg: configparser.ConfigParser, sect: str, key: str, fb: int) -> int:
    # use get(..., fallback=) then cast, so stub typing is happy
    return int(_get(cfg, sect, key, str(fb)))

def _getfloat(cfg: configparser.ConfigParser, sect: str, key: str, fb: float) -> float:
    return float(_get(cfg, sect, key, str(fb)))

def canonical_pair(a: str, b: str):
    return tuple(sorted((a, b)))

def run_script(name: str, scripts_dir: Path, timeout: int = 900):
    print(f"\n>>> Running {name} ...")
    proc = subprocess.run(
        ["python", str(scripts_dir / name)],
        capture_output=True,
        text=True,
        timeout=timeout
    )
    print(proc.stdout)  # always show stdout
    if proc.returncode != 0:
        print(proc.stderr)
        sys.exit(proc.returncode)
    print(f"OK: {name}")

# ---------- config ----------
BASE_DIR   = Path(__file__).resolve().parent.parent
cfg        = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")

OUTPUT_DIR = BASE_DIR / _get(cfg, "PATHS", "output_dir", "scripts_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCRIPTS_DIR = Path(__file__).parent
TIMEOUT     = 900

TOP_POOL_CORR  = _getint(cfg, "SCREENING", "top_pool_corr",  100)
TOP_POOL_PVAL  = _getint(cfg, "SCREENING", "top_pool_pval",  100)
TOP_N_COMBINED = _getint(cfg, "SCREENING", "top_n_combined", 50)

W_P    = _getfloat(cfg, "WEIGHTS", "w_p",    0.75)  # p-value weight
W_CORR = _getfloat(cfg, "WEIGHTS", "w_corr", 0.25)  # corr weight

# ---------- main ----------
def main():
    run_script("correlation.py",  SCRIPTS_DIR, TIMEOUT)
    run_script("cointegrated.py", SCRIPTS_DIR, TIMEOUT)

    corr_all  = OUTPUT_DIR / "all_correlated_pairs.csv"
    coint_all = OUTPUT_DIR / "all_cointegrated_pairs.csv"
    if not corr_all.exists() or not coint_all.exists():
        sys.exit("Missing CSVs. Ensure correlation.py & cointegrated.py wrote them.")

    corr_df  = pd.read_csv(corr_all)   # sym1, sym2, corr
    coint_df = pd.read_csv(coint_all)  # sym1, sym2, p_value

    # keep top pools
    corr_df  = corr_df.sort_values("corr", ascending=False).head(TOP_POOL_CORR)
    coint_df = coint_df.sort_values("p_value", ascending=True).head(TOP_POOL_PVAL)

    # canonicalize for merge
    corr_df[["a", "b"]]  = corr_df.apply(lambda r: canonical_pair(r["sym1"], r["sym2"]),
                                         axis=1, result_type="expand")
    coint_df[["a", "b"]] = coint_df.apply(lambda r: canonical_pair(r["sym1"], r["sym2"]),
                                          axis=1, result_type="expand")
    corr_df  = corr_df.drop(columns=["sym1", "sym2"])
    coint_df = coint_df.drop(columns=["sym1", "sym2"])

    merged = pd.merge(corr_df, coint_df, on=["a", "b"], how="inner")
    if merged.empty:
        print("No overlap between lists. Increase TOP_POOL_* values.")
        sys.exit(0)

    # ranks
    merged["rank_p"]    = merged["p_value"].rank(method="first")                # ASC
    merged["rank_corr"] = merged["corr"].rank(method="first", ascending=False)  # DESC

    # normalize 0..1
    merged["rank_p_norm"]    = (merged["rank_p"]    - 1) / (merged["rank_p"].max()    - 1)
    merged["rank_corr_norm"] = (merged["rank_corr"] - 1) / (merged["rank_corr"].max() - 1)

    merged["score"] = W_P * merged["rank_p_norm"] + W_CORR * merged["rank_corr_norm"]

    merged = merged.sort_values("score").head(TOP_N_COMBINED)

    out_csv = OUTPUT_DIR / "top_best_pairs.csv"
    merged.to_csv(out_csv, index=False)

    print(f"\n=== Top {TOP_N_COMBINED} combined pairs ===")
    for _, r in merged.iterrows():
        print(f"{r['a']} & {r['b']}  corr={r['corr']:.3f}  p={r['p_value']:.2e}  score={r['score']:.3f}")

    print("\nSaved ->", out_csv)

if __name__ == "__main__":
    main()
