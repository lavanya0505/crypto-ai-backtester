"""
walk_forward.py — Walk-forward validation engine.

Walk-forward testing is the industry standard for avoiding overfitting.
It splits data into rolling windows:
  - Train on N months  → optimise parameters
  - Test  on M months  → record out-of-sample performance
  - Roll window forward by M months → repeat

This tells you whether the strategy works on data it NEVER saw during
optimisation — which is what live trading actually looks like.

Common mistake: optimising parameters on the full dataset, then reporting
results on the same full dataset. That's in-sample only — circular and useless.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from core.signals   import generate_signals
from core.backtester import backtest
from core.metrics   import performance_metrics


def walk_forward_test(
    df:             pd.DataFrame,
    strategy:       str   = "rsi",
    train_months:   int   = 12,   # months to optimise on
    test_months:    int   = 3,    # months to test on (out-of-sample)
    initial_capital: float = 1000.0,
    stop_loss_pct:  Optional[float] = None,
    take_profit_pct: Optional[float] = None,
    # Parameter grid to search over
    entry_range:    List[int] = None,
    exit_range:     List[int] = None,
    method:         str = "wilder",
) -> Dict:
    """
    Runs walk-forward optimisation.

    Returns dict with:
      windows       : list of per-window results
      oos_equity    : stitched out-of-sample equity curve
      oos_sharpe    : overall out-of-sample Sharpe
      oos_cagr      : annualised return on out-of-sample data
      is_vs_oos     : comparison table (in-sample vs out-of-sample)
    """
    if entry_range is None: entry_range = [60, 65, 70, 75, 80]
    if exit_range  is None: exit_range  = [20, 25, 30, 35, 40]

    # ── Build rolling windows ─────────────────────────────────────────────────
    windows      = []
    oos_segments = []
    start_idx    = 0

    train_days = train_months * 30
    test_days  = test_months  * 30

    while start_idx + train_days + test_days <= len(df):
        train_end   = start_idx + train_days
        test_end    = train_end + test_days
        train_df    = df.iloc[start_idx : train_end]
        test_df     = df.iloc[train_end  : test_end]

        # ── In-sample: grid search for best Sharpe ────────────────────────────
        best_sharpe = -999
        best_entry  = 70
        best_exit   = 30

        for ent in entry_range:
            for ext in exit_range:
                if ent <= ext: continue
                try:
                    sig = generate_signals(train_df, strategy=strategy,
                                           entry_threshold=ent, exit_threshold=ext,
                                           method=method)
                    res = backtest(sig, initial_capital, stop_loss_pct, take_profit_pct)
                    m   = performance_metrics(res, initial_capital)
                    if m["sharpe"] > best_sharpe:
                        best_sharpe = m["sharpe"]
                        best_entry  = ent
                        best_exit   = ext
                except Exception:
                    continue

        # ── Out-of-sample: apply best params to test data ─────────────────────
        try:
            sig_oos = generate_signals(test_df, strategy=strategy,
                                       entry_threshold=best_entry,
                                       exit_threshold=best_exit, method=method)
            res_oos = backtest(sig_oos, initial_capital, stop_loss_pct, take_profit_pct)
            m_oos   = performance_metrics(res_oos, initial_capital)

            # Re-base equity to continue from previous window's end
            if oos_segments:
                scale = oos_segments[-1]["equity"].iloc[-1] / initial_capital
                eq_scaled = res_oos.equity_curve * scale
            else:
                eq_scaled = res_oos.equity_curve

            oos_segments.append({
                "window":       len(windows),
                "train_start":  train_df.index[0],
                "train_end":    train_df.index[-1],
                "test_start":   test_df.index[0],
                "test_end":     test_df.index[-1],
                "best_entry":   best_entry,
                "best_exit":    best_exit,
                "is_sharpe":    round(best_sharpe, 3),
                "oos_sharpe":   round(m_oos["sharpe"], 3),
                "oos_cagr":     round(m_oos["cagr"], 2),
                "oos_trades":   m_oos["total_trades"],
                "equity":       eq_scaled,
            })
        except Exception as e:
            print(f"[wf] Window {len(windows)} OOS failed: {e}")

        windows.append(len(windows))
        start_idx += test_days   # roll forward by test window size

    if not oos_segments:
        return {"error": "Not enough data for walk-forward windows."}

    # ── Stitch OOS equity ─────────────────────────────────────────────────────
    oos_equity = pd.concat([s["equity"] for s in oos_segments]).sort_index()
    oos_ret    = oos_equity.pct_change().fillna(0)
    oos_std    = oos_ret.std()
    oos_sharpe = (oos_ret.mean() / oos_std * np.sqrt(365)) if oos_std else 0
    n_years    = len(oos_equity) / 365
    oos_cagr   = ((oos_equity.iloc[-1] / oos_equity.iloc[0]) ** (1/n_years) - 1) * 100 if n_years else 0

    # ── IS vs OOS comparison ──────────────────────────────────────────────────
    is_vs_oos = pd.DataFrame([{
        "Window":     i+1,
        "Train":      f"{s['train_start'].date()} → {s['train_end'].date()}",
        "Test":       f"{s['test_start'].date()} → {s['test_end'].date()}",
        "Best Entry": s["best_entry"],
        "Best Exit":  s["best_exit"],
        "IS Sharpe":  s["is_sharpe"],
        "OOS Sharpe": s["oos_sharpe"],
        "OOS CAGR%":  s["oos_cagr"],
        "OOS Trades": s["oos_trades"],
    } for i, s in enumerate(oos_segments)])

    return {
        "segments":   oos_segments,
        "oos_equity": oos_equity,
        "oos_sharpe": round(oos_sharpe, 3),
        "oos_cagr":   round(oos_cagr, 2),
        "is_vs_oos":  is_vs_oos,
        "n_windows":  len(oos_segments),
    }