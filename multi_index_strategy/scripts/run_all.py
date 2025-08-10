#!/usr/bin/env python3
"""
Master script to run the full pair trading pipeline and generate a PDF report.
Follows the research workflow: align data, correlation, cointegration, ADF, parameter sweep, main, report, walk-forward, plots, PDF.
Prints progress for each step. Works for any pair/config.
"""
import subprocess
import sys
from pathlib import Path
import configparser

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
OUTPUT_DIR = None

# Read config for output_dir
cfg = configparser.ConfigParser()
cfg.read(BASE_DIR / "config.ini")
OUTPUT_DIR = Path(cfg["PATHS"]["output_dir"])
PLOTS_DIR = OUTPUT_DIR / "plots"

steps = [
    ("Align Data (main.py, up to aligned_prices.csv)", [sys.executable, str(SCRIPTS_DIR / "load_and_clean.py")]),
    ("Correlation Matrix", [sys.executable, str(SCRIPTS_DIR / "correlation_analysis.py")]),
    ("Cointegration Test", [sys.executable, str(SCRIPTS_DIR / "cointegration_test.py")]),
    ("ADF Test", [sys.executable, str(SCRIPTS_DIR / "adf_test.py")]),
    ("Parameter Sweep", [sys.executable, str(SCRIPTS_DIR / "parameter_sweep.py")]),
    ("Main Backtest (main.py, FINAL params)", [sys.executable, str(BASE_DIR / "main.py")]),
    ("Performance Report", [sys.executable, str(SCRIPTS_DIR / "performance_report.py")]),
    ("Walk-Forward Analysis", [sys.executable, str(SCRIPTS_DIR / "walk_forward.py")]),
    ("Plotting", [sys.executable, str(SCRIPTS_DIR / "plot_analysis.py")]),
]

for step_name, cmd in steps:
    print(f"\nProcessing: {step_name} ...", flush=True)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        print(f"{step_name} Done.\n", flush=True)
    except subprocess.CalledProcessError as e:
        print(f"Error in {step_name}:\n{e.stderr}", file=sys.stderr)
        sys.exit(1)

# --- PDF Report Generation ---
print("\nProcessing: PDF Report Generation ...", flush=True)
try:
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    from fpdf import FPDF

    BASE_SYM  = cfg["SYMBOLS"]["base"].strip()
    PAIR_SYMS = [s.strip() for s in cfg["SYMBOLS"]["pairs"].split(",")]

    # -------- helper: stats with 7.5 bps per entry/exit --------
    def compute_stats(out_dir: Path, cfg_obj: configparser.ConfigParser):
        freq = 390 * 252
        cum = pd.read_csv(out_dir / "cum_pnl.csv", index_col=0, parse_dates=True)["strategy_pnl"]
        sig = pd.read_csv(out_dir / "signals.csv",  index_col=0, parse_dates=True)

        per_event = 0.00075  # 0.075%

        ret_gross = cum.diff().fillna(0.0)
        cum_gross = (1 + ret_gross).cumprod()

        prev = sig.shift(1).fillna(0)
        entry_evt = ((prev == 0) & (sig != 0)).any(axis=1).astype(int).to_numpy()
        exit_evt  = ((prev != 0) & (sig == 0)).any(axis=1).astype(int).to_numpy()
        events    = np.where(entry_evt + exit_evt > 0, 1, 0)

        cost_series = pd.Series(events, index=ret_gross.index, dtype=float) * per_event
        ret_net  = ret_gross - cost_series
        cum_net  = (1 + ret_net).cumprod()

        start_units        = 1.0
        gross_end_units    = float(cum_gross.iloc[-1])
        net_end_units      = float(cum_net.iloc[-1])
        gross_profit_units = gross_end_units - 1.0
        total_cost_units   = gross_end_units - net_end_units
        net_profit_units   = net_end_units - 1.0

        ann_ret = float(ret_net.mean() * freq)
        ann_vol = float(ret_net.std(ddof=0) * np.sqrt(freq))
        sharpe  = float(ann_ret / ann_vol) if ann_vol else 0.0
        mdd     = float((cum_net / cum_net.cummax() - 1).min())

        stats = {
            "per_event": per_event,
            "entries": int(entry_evt.sum()),
            "exits":   int(exit_evt.sum()),
            "events":  int(events.sum()),
            "start_units": start_units,
            "gross_end_units": gross_end_units,
            "net_end_units":   net_end_units,
            "gross_profit_units": gross_profit_units,
            "total_cost_units":   total_cost_units,
            "net_profit_units":   net_profit_units,
            "ann_ret": ann_ret,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "mdd": mdd
        }
        return stats, cum_net

    stats, equity_curve = compute_stats(OUTPUT_DIR, cfg)

    # save equity curve plot (net)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    eq_plot_path = PLOTS_DIR / "equity_curve_net.png"
    plt.figure(figsize=(8, 4))
    equity_curve.plot()
    plt.title("Equity Curve (Net of Costs)")
    plt.ylabel("Units")
    plt.xlabel("Time")
    plt.tight_layout()
    plt.savefig(eq_plot_path, dpi=150)
    plt.close()

    # ------------ build PDF ------------
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Pair Trading Report", ln=True, align='C')
    pdf.ln(5)

    # Config summary
    pdf.set_font("Arial", '', 12)
    pdf.multi_cell(0, 7,
        f"Base: {BASE_SYM}\nPairs: {', '.join(PAIR_SYMS)}\nVIX: {cfg['SYMBOLS'].get('vix','')}")
    pdf.ln(3)

    # Performance table
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Performance (Net of 0.075% per Entry/Exit)", ln=True)
    pdf.set_font("Arial", '', 10)

    rows = [
        ("Cost per event",        f"{stats['per_event']:.5f}"),
        ("Entries",               f"{stats['entries']}"),
        ("Exits",                 f"{stats['exits']}"),
        ("Chargeable events",     f"{stats['events']}"),
        ("Start units",           f"{stats['start_units']:.4f}"),
        ("End units (gross)",     f"{stats['gross_end_units']:.4f}"),
        ("End units (net)",       f"{stats['net_end_units']:.4f}"),
        ("Gross profit (units)",  f"{stats['gross_profit_units']:.6f}"),
        ("Total cost (units)",    f"{stats['total_cost_units']:.6f}"),
        ("Net profit (units)",    f"{stats['net_profit_units']:.6f}"),
        ("Annualised Return",     f"{stats['ann_ret']:.2%}"),
        ("Annualised Volatility", f"{stats['ann_vol']:.2%}"),
        ("Sharpe Ratio",          f"{stats['sharpe']:.2f}"),
        ("Max Drawdown",          f"{stats['mdd']:.2%}")
    ]

    col_w = 75
    for k, v in rows:
        pdf.cell(col_w, 7, k, border=1)
        pdf.cell(col_w, 7, v, border=1, ln=True)
    pdf.ln(5)

    # Equity curve image
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Equity Curve (Net)", ln=True)
    pdf.image(str(eq_plot_path), w=180)
    pdf.ln(5)

    # Only plots for current base/pairs
    wanted = [BASE_SYM.lower()] + [s.lower() for s in PAIR_SYMS]
    plot_files = [p for p in PLOTS_DIR.glob("*.png")
                  if any(tag in p.name.lower() for tag in wanted) and p.name != eq_plot_path.name]

    for plot_file in plot_files:
        pdf.add_page()
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(0, 8, plot_file.name, ln=True)
        pdf.image(str(plot_file), w=180)

    # Save PDF
    pdf_path = OUTPUT_DIR / "pair_trading_report.pdf"
    pdf.output(str(pdf_path))
    print(f"PDF report saved to {pdf_path}")
    print("All steps completed successfully!")
except Exception as e:
    print(f"Error in PDF Report Generation: {e}", file=sys.stderr)
    sys.exit(1)
