A complete research-to-execution pipeline for pair trading on NIFTY stocks using 10+ years of minute-level data. The strategy identifies co-moving stock pairs, monitors their price spreads, and trades when they deviate beyond statistical thresholds—expecting mean reversion.

Key Features

Data Pipeline: Loads and cleans millions of minute-level rows, aligning all symbols to a common timeline.

Statistical Pair Selection:

Correlation analysis for short-term co-movement.

Cointegration & Augmented Dickey–Fuller (ADF) tests for long-term stability.

Signal Generation:

Z-score triggers for entry/exit.

Volatility regime filter using India VIX.

Position scaling, stop-loss, and time-stop logic.

Backtesting Engine: Calculates minute-by-minute P&L, annualised metrics, and Sharpe ratio.

Parameter Sweep: Grid search for optimal lookback periods and thresholds.

Walk-Forward Analysis: Rolling training/testing windows to simulate realistic performance.

Visualization: Plots of spreads, z-scores, entry/exit points, equity curves, and drawdowns.

Automated Reports: PDF performance reports including stats tables and plots.

Core Modules

load_and_clean.py – Data preprocessing & alignment.

correlation_analysis.py / cointegration_test.py / adf_test.py – Pair filtering.

ratio_engine.py – Spread, z-score, and volatility feature engineering.

strategy_signals.py – Trade signal logic with VIX gating.

backtest.py – P&L computation.

parameter_sweep.py – Hyperparameter tuning.

walk_forward.py – Rolling-window simulation.

plot_analysis.py / plot_pnl.py – Visualization utilities.

performance_report.py – Summary metrics.

run_all.py – End-to-end pipeline runner.

How It Works

Select Pairs – Find high-correlation, cointegrated stock pairs.

Monitor Spread – Compute rolling z-scores to measure divergence.

Trade on Extremes – Enter when z-score exceeds thresholds and volatility is low.

Exit on Reversion – Close positions when the spread normalizes or risk limits trigger.

Evaluate & Optimise – Use Sharpe ratio and walk-forward testing to refine.# INTRADAY PAIR TRADING NIFTY 100 STOCKS
Backtesting engine for NIFTY pair trading using 10+ years of intraday data. Finds cointegrated, highly correlated stock pairs, trades on z-score spread deviations with VIX filtering, and includes parameter tuning, walk-forward analysis, detailed P&L, and performance reports.
