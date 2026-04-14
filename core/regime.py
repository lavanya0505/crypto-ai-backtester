"""
regime.py — Market regime detection.

Regime filter: only trade when market conditions are favourable.
Most RSI strategies perform very differently in trending vs sideways markets.

Methods:
  1. MA filter   — price above/below 200-day MA (simplest, most robust)
  2. ADX filter  — trade only when trend strength > threshold
  3. Volatility  — avoid during low-vol chop (tight BB width)
  4. Composite   — combine all three for highest quality filter
"""
import pandas as pd
import numpy as np


def detect_regime(
    df:             pd.DataFrame,
    method:         str   = "ma200",
    adx_period:     int   = 14,
    adx_threshold:  float = 25.0,
    ma_period:      int   = 200,
    vol_threshold:  float = 0.02,   # min BB width ratio
) -> pd.Series:
    """
    Returns a boolean Series: True = regime is favourable for trading.
    Apply this as a filter: only enter trades when regime is True.
    Using shift(1) to avoid look-ahead.
    """
    if method == "ma200":
        # Bull regime: price > 200-day MA
        ma = df["close"].rolling(ma_period).mean()
        regime = (df["close"].shift(1) > ma.shift(1))

    elif method == "adx":
        # Trade only when ADX > threshold (trend is strong enough)
        adx = _compute_adx(df, adx_period)
        regime = (adx.shift(1) > adx_threshold)

    elif method == "volatility":
        # Trade only when volatility is above minimum (avoid chop)
        bb_width = _compute_bb_width(df)
        regime   = (bb_width.shift(1) > vol_threshold)

    elif method == "composite":
        # All three must agree — highest quality, fewest trades
        ma     = df["close"].rolling(ma_period).mean()
        adx    = _compute_adx(df, adx_period)
        bbw    = _compute_bb_width(df)
        r_ma   = (df["close"].shift(1) > ma.shift(1))
        r_adx  = (adx.shift(1) > adx_threshold)
        r_vol  = (bbw.shift(1) > vol_threshold)
        regime = r_ma & r_adx & r_vol

    elif method == "none":
        regime = pd.Series(True, index=df.index)

    else:
        raise ValueError(f"Unknown regime method: {method}")

    return regime.fillna(False).rename("regime")


def add_regime_to_signals(df: pd.DataFrame, regime: pd.Series) -> pd.DataFrame:
    """
    Mask signals that occur during unfavourable regimes.
    Buy signals outside regime are suppressed (set to 0).
    Sell signals are always allowed (you can always exit).
    """
    df = df.copy()
    df["regime"] = regime
    # Only suppress buy signals during bad regime
    df.loc[(df["signal"] == 1) & (~df["regime"]), "signal"] = 0
    return df


def _compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """ADX — Average Directional Index. Measures trend strength (not direction)."""
    high, low, close = df["high"], df["low"], df["close"]
    up_move   = high.diff()
    down_move = -low.diff()
    plus_dm   = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm  = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    prev_close = close.shift(1)
    tr = pd.concat([high - low,
                    (high - prev_close).abs(),
                    (low  - prev_close).abs()], axis=1).max(axis=1)
    alpha  = 1.0 / period
    atr    = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=alpha,  adjust=False).mean() / atr.replace(0, np.nan)
    minus_di= 100 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr.replace(0, np.nan)
    dx      = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx     = dx.ewm(alpha=alpha, adjust=False).mean()
    return adx.rename("adx")


def _compute_bb_width(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """Bollinger Band width as proxy for volatility regime."""
    mid = df["close"].rolling(period).mean()
    std = df["close"].rolling(period).std()
    return ((mid + 2*std) - (mid - 2*std)) / mid