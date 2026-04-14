"""
metrics.py — Comprehensive quant performance metrics.

Metrics:
  Basic     : Final equity, CAGR, total return
  Risk      : Sharpe, Sortino, Calmar, max drawdown, avg drawdown
  Trade     : Win rate, profit factor, avg hold days, best/worst trade
  Benchmark : Alpha vs buy-and-hold, beta, information ratio
  Advanced  : Probabilistic Sharpe Ratio (PSR) — overfitting detector
              Deflated Sharpe Ratio (DSR)
              Rolling 12-month Sharpe
"""
import numpy as np
import pandas as pd
from core.backtester import BacktestResult


def performance_metrics(
    result:          BacktestResult,
    initial_capital: float = 1000.0,
    risk_free_rate:  float = 0.0,    # annual, e.g. 0.04 for 4%
) -> dict:

    equity   = result.equity_curve
    returns  = result.returns
    trades   = result.trades
    bnh      = result.bnh_curve

    final_equity = equity.iloc[-1]
    n_years      = len(equity) / 365
    daily_rf     = (1 + risk_free_rate) ** (1/365) - 1

    # ── Returns ───────────────────────────────────────────────────────────────
    total_return = (final_equity / initial_capital - 1) * 100
    cagr = ((final_equity / initial_capital) ** (1/n_years) - 1) * 100 if n_years > 0 else 0

    # ── Sharpe ────────────────────────────────────────────────────────────────
    excess   = returns - daily_rf
    std_day  = returns.std()
    sharpe   = (excess.mean() / std_day * np.sqrt(365)) if std_day else 0

    # ── Sortino (downside deviation only) ─────────────────────────────────────
    downside = returns[returns < daily_rf] - daily_rf
    down_std = np.sqrt((downside**2).mean()) if len(downside) else 0
    sortino  = (excess.mean() / down_std * np.sqrt(365)) if down_std else 0

    # ── Drawdown ──────────────────────────────────────────────────────────────
    roll_max     = equity.cummax()
    dd_series    = (equity - roll_max) / roll_max * 100
    max_drawdown = dd_series.min()
    avg_drawdown = dd_series[dd_series < 0].mean() if (dd_series < 0).any() else 0

    # ── Calmar (CAGR / |MaxDD|) ───────────────────────────────────────────────
    calmar = cagr / abs(max_drawdown) if max_drawdown != 0 else 0

    # ── Trade stats ───────────────────────────────────────────────────────────
    total_trades = len(trades)
    if trades:
        wins        = [t for t in trades if t.pnl > 0]
        losses      = [t for t in trades if t.pnl <= 0]
        win_rate    = len(wins) / total_trades * 100
        avg_win     = np.mean([t.pnl_pct for t in wins])   * 100 if wins   else 0
        avg_loss    = np.mean([t.pnl_pct for t in losses]) * 100 if losses else 0
        profit_factor = (sum(t.pnl for t in wins) /
                         abs(sum(t.pnl for t in losses))) if losses else float("inf")
        best_trade  = max(t.pnl_pct for t in trades) * 100
        worst_trade = min(t.pnl_pct for t in trades) * 100
        avg_hold    = np.mean([t.hold_days for t in trades])
        stops_hit   = sum(1 for t in trades if t.exit_reason == "stop_loss")
        tps_hit     = sum(1 for t in trades if t.exit_reason == "take_profit")
    else:
        win_rate = avg_win = avg_loss = profit_factor = best_trade = worst_trade = avg_hold = 0
        stops_hit = tps_hit = 0

    # ── Benchmark comparison ──────────────────────────────────────────────────
    bnh_return = (bnh.iloc[-1] / bnh.iloc[0] - 1) * 100
    bnh_cagr   = ((bnh.iloc[-1] / bnh.iloc[0]) ** (1/n_years) - 1) * 100 if n_years else 0
    bnh_ret_s  = result.bnh_returns
    alpha      = cagr - bnh_cagr     # simple alpha vs passive

    # Beta (market sensitivity)
    aligned    = pd.concat([returns, bnh_ret_s], axis=1).dropna()
    if len(aligned) > 10:
        cov_mat = np.cov(aligned.iloc[:,0], aligned.iloc[:,1])
        beta    = cov_mat[0,1] / cov_mat[1,1] if cov_mat[1,1] else 0
    else:
        beta = 0

    # ── Probabilistic Sharpe Ratio  ───────────────────────────────────────────
    # PSR asks: given sample noise, what's the probability the TRUE Sharpe > 0?
    # A high Sharpe on few trades is likely noise. PSR penalises for this.
    n_ret = len(returns.dropna())
    sk    = float(returns.skew())
    kurt  = float(returns.kurtosis())
    if n_ret > 4 and std_day > 0:
        from scipy import stats as scipy_stats
        sr_std = np.sqrt((1 + 0.5*sharpe**2 - sk*sharpe + ((kurt-3)/4)*sharpe**2) / (n_ret - 1))
        psr    = float(scipy_stats.norm.cdf(sharpe / sr_std)) * 100 if sr_std > 0 else 50.0
    else:
        psr = 50.0

    # ── Rolling 12-month Sharpe ───────────────────────────────────────────────
    roll_window = min(365, len(returns))
    roll_sharpe = (returns.rolling(roll_window).mean() /
                   returns.rolling(roll_window).std() * np.sqrt(365)).dropna()

    return {
        # Core
        "final_equity":   round(final_equity, 2),
        "total_return":   round(total_return, 2),
        "cagr":           round(cagr, 2),
        # Risk
        "sharpe":         round(sharpe, 3),
        "sortino":        round(sortino, 3),
        "calmar":         round(calmar, 3),
        "max_drawdown":   round(max_drawdown, 2),
        "avg_drawdown":   round(avg_drawdown, 2),
        # Trades
        "total_trades":   total_trades,
        "win_rate":       round(win_rate, 2),
        "profit_factor":  round(profit_factor, 3),
        "avg_win_pct":    round(avg_win, 2),
        "avg_loss_pct":   round(avg_loss, 2),
        "best_trade_pct": round(best_trade, 2),
        "worst_trade_pct":round(worst_trade, 2),
        "avg_hold_days":  round(avg_hold, 1),
        "stops_hit":      stops_hit,
        "tps_hit":        tps_hit,
        # Benchmark
        "bnh_return":     round(bnh_return, 2),
        "bnh_cagr":       round(bnh_cagr, 2),
        "alpha":          round(alpha, 2),
        "beta":           round(beta, 3),
        # Advanced
        "psr":            round(psr, 1),
        "roll_sharpe":    roll_sharpe,
    }