"""
run_backtest.py — CLI runner: runs BTC + ETH, compares SMA vs Wilder RSI,
                  prints a parameter sweep, and saves equity curve plots.

Usage:  python run_backtest.py
"""

import os, sys
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")          # headless — no display required
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from core.data_fetcher import fetch_data
from core.signals      import generate_signals
from core.backtester   import backtest
from core.metrics      import performance_metrics

os.makedirs("output", exist_ok=True)
INITIAL_CAPITAL = 1000.0
SYMBOLS         = ["BTC/USDT", "ETH/USDT"]


def run_single(symbol, entry=70, exit_=30, method="wilder", period=14):
    df  = fetch_data(symbol)
    df  = generate_signals(df, rsi_period=period,
                            entry_threshold=entry, exit_threshold=exit_,
                            method=method)
    res = backtest(df, initial_capital=INITIAL_CAPITAL)
    m   = performance_metrics(res, initial_capital=INITIAL_CAPITAL)
    return res, m


def plot_equity(equity, symbol, method, filename):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(equity.index, equity.values, color="#3182ce", linewidth=1.5)
    ax.axhline(INITIAL_CAPITAL, color="gray", linestyle="--", linewidth=0.8)
    ax.fill_between(equity.index, INITIAL_CAPITAL, equity.values,
                    where=(equity.values >= INITIAL_CAPITAL), alpha=0.15, color="#3182ce")
    ax.fill_between(equity.index, INITIAL_CAPITAL, equity.values,
                    where=(equity.values < INITIAL_CAPITAL), alpha=0.2, color="red")
    ax.set_title(f"{symbol} — {method.upper()} RSI Equity Curve")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  Saved → {filename}")


def parameter_sweep(symbol, method="wilder"):
    """Quick grid search over entry / exit thresholds."""
    print(f"\n{'='*60}")
    print(f"  Parameter sweep: {symbol} ({method} RSI)")
    print(f"{'='*60}")
    print(f"  {'Entry':>6}  {'Exit':>6}  {'Equity':>10}  {'CAGR%':>7}  {'Sharpe':>8}  {'MaxDD%':>8}")
    print(f"  {'-'*55}")

    results = []
    for entry in range(60, 86, 5):
        for exit_ in range(15, 41, 5):
            if entry <= exit_:
                continue
            _, m = run_single(symbol, entry=entry, exit_=exit_, method=method)
            results.append((entry, exit_, m))
            print(f"  {entry:>6}  {exit_:>6}  "
                  f"${m['final_equity']:>9,.2f}  "
                  f"{m['cagr']:>6.1f}%  "
                  f"{m['sharpe']:>8.3f}  "
                  f"{m['max_drawdown']:>7.1f}%")

    best = max(results, key=lambda x: x[2]["sharpe"])
    print(f"\n  ✅ Best Sharpe: entry={best[0]}, exit={best[1]}, "
          f"Sharpe={best[2]['sharpe']:.3f}, CAGR={best[2]['cagr']:.1f}%")
    return best


# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n🚀  CryptoMind AI Backtester — CLI Mode")
    print("=" * 60)

    for symbol in SYMBOLS:
        print(f"\n📊  {symbol}")
        for method in ["sma", "wilder"]:
            res, m = run_single(symbol, method=method)
            print(f"  [{method.upper():>6}]  "
                  f"Equity=${m['final_equity']:,.2f}  "
                  f"CAGR={m['cagr']}%  "
                  f"Sharpe={m['sharpe']}  "
                  f"MaxDD={m['max_drawdown']}%  "
                  f"Trades={m['total_trades']}")
            safe = symbol.replace("/","_")
            plot_equity(res.equity_curve, symbol, method,
                        f"output/{safe}_{method}_equity.png")

    # ── Compare SMA vs Wilder on BTC ─────────────────────────────────────────
    print("\n" + "="*60)
    print("  SMA-RSI vs Wilder-RSI on BTC/USDT (default params)")
    print("="*60)
    _, sma_m    = run_single("BTC/USDT", method="sma")
    _, wilder_m = run_single("BTC/USDT", method="wilder")

    winner = "Wilder" if wilder_m["sharpe"] > sma_m["sharpe"] else "SMA"
    print(f"  SMA    Sharpe: {sma_m['sharpe']}   CAGR: {sma_m['cagr']}%")
    print(f"  Wilder Sharpe: {wilder_m['sharpe']}   CAGR: {wilder_m['cagr']}%")
    print(f"\n  🏆  {winner} RSI performs better on BTC/USDT (by Sharpe ratio)")

    # ── Parameter sweep ───────────────────────────────────────────────────────
    parameter_sweep("BTC/USDT", method="wilder")


if __name__ == "__main__":
    main()