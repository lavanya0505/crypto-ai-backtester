"""
signals.py — Multi-strategy signal generator.

Strategies:
  'rsi'       : RSI crossover (original)
  'macd'      : MACD line crosses signal line
  'bb'        : Price touches Bollinger Band extremes
  'ema_cross' : Fast EMA crosses slow EMA
  'combined'  : RSI + MACD must agree (reduces false signals)

ALL signals use shift(1) — zero look-ahead bias.
"""
import pandas as pd
import numpy as np
from core.indicators import compute_rsi, compute_macd, compute_bollinger, compute_ema_cross


def generate_signals(
    df: pd.DataFrame,
    strategy:        str   = "rsi",
    rsi_period:      int   = 14,
    entry_threshold: float = 70.0,
    exit_threshold:  float = 30.0,
    method:          str   = "wilder",
    macd_fast:       int   = 12,
    macd_slow:       int   = 26,
    macd_signal:     int   = 9,
    bb_period:       int   = 20,
    bb_std:          float = 2.0,
    ema_fast:        int   = 9,
    ema_slow:        int   = 21,
) -> pd.DataFrame:
    """
    Returns df with added indicator columns + 'signal' (1=buy, -1=sell, 0=hold).
    All decisions based on previous closed candle — no look-ahead.
    """
    df = df.copy()

    # ── Always compute RSI (needed for display) ──────────────────────────────
    df["rsi"] = compute_rsi(df["close"], period=rsi_period, method=method)

    if strategy == "rsi":
        rp, rp2 = df["rsi"].shift(1), df["rsi"].shift(2)
        buy  = (rp >= entry_threshold) & (rp2 < entry_threshold)
        sell = (rp <= exit_threshold)  & (rp2 > exit_threshold)

    elif strategy == "macd":
        macd_df = compute_macd(df["close"], macd_fast, macd_slow, macd_signal)
        df = pd.concat([df, macd_df], axis=1)
        # Buy: MACD line crosses ABOVE signal line
        m, s = df["macd"].shift(1), df["macd_sig"].shift(1)
        m2, s2 = df["macd"].shift(2), df["macd_sig"].shift(2)
        buy  = (m > s)  & (m2 <= s2)
        sell = (m < s)  & (m2 >= s2)

    elif strategy == "bb":
        bb_df = compute_bollinger(df["close"], bb_period, bb_std)
        df = pd.concat([df, bb_df], axis=1)
        # Buy: price crosses above lower band (oversold bounce)
        close_p  = df["close"].shift(1)
        lower_p  = df["bb_lower"].shift(1)
        lower_p2 = df["bb_lower"].shift(2)
        close_p2 = df["close"].shift(2)
        upper_p  = df["bb_upper"].shift(1)
        upper_p2 = df["bb_upper"].shift(2)
        buy  = (close_p > lower_p) & (close_p2 <= lower_p2)
        sell = (close_p < upper_p) & (close_p2 >= upper_p2)

    elif strategy == "ema_cross":
        ema_df = compute_ema_cross(df["close"], ema_fast, ema_slow)
        df = pd.concat([df, ema_df], axis=1)
        sp, sp2 = df["ema_spread"].shift(1), df["ema_spread"].shift(2)
        buy  = (sp > 0)  & (sp2 <= 0)   # fast crosses above slow
        sell = (sp < 0)  & (sp2 >= 0)   # fast crosses below slow

    elif strategy == "combined":
        # RSI AND MACD must agree — far fewer signals, much higher quality
        macd_df = compute_macd(df["close"], macd_fast, macd_slow, macd_signal)
        df = pd.concat([df, macd_df], axis=1)
        rp, rp2 = df["rsi"].shift(1), df["rsi"].shift(2)
        m, s    = df["macd"].shift(1), df["macd_sig"].shift(1)
        m2, s2  = df["macd"].shift(2), df["macd_sig"].shift(2)
        rsi_buy  = (rp >= entry_threshold) & (rp2 < entry_threshold)
        macd_buy = (m > s) & (m2 <= s2)
        rsi_sell = (rp <= exit_threshold)  & (rp2 > exit_threshold)
        macd_sell= (m < s) & (m2 >= s2)
        buy  = rsi_buy  & macd_buy
        sell = rsi_sell & macd_sell

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    df["signal"] = 0
    df.loc[buy,  "signal"] =  1
    df.loc[sell, "signal"] = -1
    return df