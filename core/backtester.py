"""
backtester.py — Production backtesting engine.

Features:
  ✓ Stop-loss      : Fixed % or ATR-based
  ✓ Take-profit    : Fixed % target
  ✓ Position sizing: Full / Kelly criterion / Fixed fraction
  ✓ Realistic costs: taker fee, slippage
  ✓ Buy & hold benchmark auto-computed for comparison

Stop-loss/take-profit are checked on each bar's high/low 
(not just close) to simulate intrabar triggers.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from core.indicators import compute_atr

# ── Cost constants ────────────────────────────────────────────────────────────
TAKER_FEE = 0.0005   # 0.05%
SLIPPAGE  = 0.001    # 0.10%


@dataclass
class Trade:
    entry_date:   pd.Timestamp
    exit_date:    Optional[pd.Timestamp] = None
    entry_price:  float = 0.0
    exit_price:   float = 0.0
    pnl:          float = 0.0
    pnl_pct:      float = 0.0
    exit_reason:  str   = "signal"   # 'signal' | 'stop_loss' | 'take_profit'
    hold_days:    int   = 0


@dataclass
class BacktestResult:
    equity_curve:  pd.Series
    bnh_curve:     pd.Series          # buy-and-hold benchmark
    trades:        List[Trade]
    returns:       pd.Series
    bnh_returns:   pd.Series


def backtest(
    df:               pd.DataFrame,
    initial_capital:  float = 1000.0,
    stop_loss_pct:    Optional[float] = None,   # e.g. 0.08  = 8% stop
    take_profit_pct:  Optional[float] = None,   # e.g. 0.20  = 20% target
    use_atr_stop:     bool  = False,            # ATR-based stop instead of fixed %
    atr_multiplier:   float = 2.0,              # stop = entry - atr_mult * ATR
    sizing:           str   = "full",           # 'full' | 'half' | 'kelly'
    kelly_win_rate:   float = 0.5,
    kelly_avg_win:    float = 0.05,
    kelly_avg_loss:   float = 0.03,
) -> BacktestResult:
    """
    Event-driven backtest loop with stop-loss and take-profit.

    Intrabar stop check: if the low of a bar goes below the stop price,
    we assume the stop was hit at the stop price (conservative fill).
    """
    # ── ATR for dynamic stops ─────────────────────────────────────────────────
    if use_atr_stop:
        df = df.copy()
        df["_atr"] = compute_atr(df)

    # ── Position size fraction ────────────────────────────────────────────────
    if sizing == "kelly":
        b  = kelly_avg_win / kelly_avg_loss if kelly_avg_loss else 1
        kf = (kelly_win_rate * b - (1 - kelly_win_rate)) / b
        size_frac = max(0.1, min(0.5, kf * 0.5))   # half-Kelly, capped 10–50%
    elif sizing == "half":
        size_frac = 0.5
    else:
        size_frac = 1.0

    equity      = initial_capital
    position    = 0.0
    entry_price = 0.0
    stop_price  = None
    tp_price    = None
    entry_date  = None

    equity_curve: List[float] = []
    trades:       List[Trade] = []

    for ts, row in df.iterrows():
        close  = row["close"]
        high   = row["high"]
        low    = row["low"]
        sig    = row["signal"]

        # ── Intrabar stop-loss check ──────────────────────────────────────────
        if position > 0 and stop_price is not None and low <= stop_price:
            fill   = stop_price * (1 - SLIPPAGE) * (1 - TAKER_FEE)
            pnl    = position * fill - equity * size_frac
            pnl_pct= (fill - entry_price) / entry_price
            days   = (ts - entry_date).days if entry_date else 0
            trades.append(Trade(entry_date, ts, entry_price, fill,
                                pnl, pnl_pct, "stop_loss", days))
            equity     += pnl
            position    = 0.0
            stop_price  = None
            tp_price    = None

        # ── Intrabar take-profit check ────────────────────────────────────────
        elif position > 0 and tp_price is not None and high >= tp_price:
            fill   = tp_price * (1 - SLIPPAGE) * (1 - TAKER_FEE)
            pnl    = position * fill - equity * size_frac
            pnl_pct= (fill - entry_price) / entry_price
            days   = (ts - entry_date).days if entry_date else 0
            trades.append(Trade(entry_date, ts, entry_price, fill,
                                pnl, pnl_pct, "take_profit", days))
            equity     += pnl
            position    = 0.0
            stop_price  = None
            tp_price    = None

        # ── Signal entry ──────────────────────────────────────────────────────
        elif sig == 1 and position == 0:
            trade_equity = equity * size_frac
            fill_price   = close * (1 + SLIPPAGE) * (1 + TAKER_FEE)
            position     = trade_equity / fill_price
            entry_price  = fill_price
            entry_date   = ts

            # Set stop and TP levels
            if use_atr_stop and "_atr" in row and not np.isnan(row["_atr"]):
                stop_price = entry_price - atr_multiplier * row["_atr"]
            elif stop_loss_pct:
                stop_price = entry_price * (1 - stop_loss_pct)
            else:
                stop_price = None

            tp_price = entry_price * (1 + take_profit_pct) if take_profit_pct else None

        # ── Signal exit ───────────────────────────────────────────────────────
        elif sig == -1 and position > 0:
            fill   = close * (1 - SLIPPAGE) * (1 - TAKER_FEE)
            pnl    = position * fill - equity * size_frac
            pnl_pct= (fill - entry_price) / entry_price
            days   = (ts - entry_date).days if entry_date else 0
            trades.append(Trade(entry_date, ts, entry_price, fill,
                                pnl, pnl_pct, "signal", days))
            equity     += pnl
            position    = 0.0
            stop_price  = None
            tp_price    = None

        # ── Mark-to-market ────────────────────────────────────────────────────
        equity_curve.append(position * close + (equity * (1 - size_frac) if position > 0 else equity))

    eq_series  = pd.Series(equity_curve, index=df.index, name="equity")
    returns    = eq_series.pct_change().fillna(0)

    # ── Buy-and-hold benchmark ────────────────────────────────────────────────
    bnh = (df["close"] / df["close"].iloc[0]) * initial_capital
    bnh.name = "bnh"
    bnh_returns = bnh.pct_change().fillna(0)

    return BacktestResult(
        equity_curve=eq_series, bnh_curve=bnh,
        trades=trades, returns=returns, bnh_returns=bnh_returns,
    )