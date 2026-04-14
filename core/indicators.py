"""
indicators.py — All technical indicators, hand-coded (no TA-Lib).
RSI, MACD, Bollinger Bands, EMA crossover, ATR
"""
import pandas as pd
import numpy as np


def compute_rsi(series: pd.Series, period: int = 14, method: str = "wilder") -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    if method == "sma":
        avg_gain = gain.rolling(window=period, min_periods=period).mean()
        avg_loss = loss.rolling(window=period, min_periods=period).mean()
    elif method == "wilder":
        alpha    = 1.0 / period
        avg_gain = gain.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
    else:
        raise ValueError(f"Unknown RSI method: {method}")
    rs  = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.rename(f"rsi_{method}_{period}")


def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line, histogram."""
    ema_fast    = series.ewm(span=fast,   adjust=False).mean()
    ema_slow    = series.ewm(span=slow,   adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram   = macd_line - signal_line
    return pd.DataFrame({"macd": macd_line, "macd_sig": signal_line, "macd_hist": histogram})


def compute_bollinger(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: upper, middle, lower, %B, width."""
    middle = series.rolling(window=period, min_periods=period).mean()
    std    = series.rolling(window=period, min_periods=period).std()
    upper  = middle + std_dev * std
    lower  = middle - std_dev * std
    pct_b  = (series - lower) / (upper - lower)
    width  = (upper - lower) / middle
    return pd.DataFrame({"bb_upper": upper, "bb_middle": middle, "bb_lower": lower,
                          "bb_pct_b": pct_b, "bb_width": width})


def compute_ema_cross(series: pd.Series, fast: int = 9, slow: int = 21) -> pd.DataFrame:
    """Fast/slow EMA and spread (positive = bullish momentum)."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    return pd.DataFrame({"ema_fast": ema_fast, "ema_slow": ema_slow,
                          "ema_spread": ema_fast - ema_slow})


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ATR — Wilder smoothed. Used for volatility-scaled stop-losses."""
    prev_close = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - prev_close).abs(),
                    (df["low"]  - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0/period, min_periods=period, adjust=False).mean().rename(f"atr_{period}")