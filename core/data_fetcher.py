"""
data_fetcher.py — Data layer with SQLite caching + external data sources.

Sources:
  1. Binance OHLCV via ccxt  (price data)
  2. Fear & Greed Index API  (free sentiment signal)
  3. Funding rate from Binance perpetuals (on-chain signal)

Storage: SQLite database (faster than CSV, queryable, concurrent-safe).
CSV fallback still supported for compatibility.
"""
import os
import sqlite3
import json
import requests
import ccxt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH  = os.path.join(DATA_DIR, "market_data.db")


# ─────────────────────────────────────────────────────────────────────────────
#  SQLite helpers
# ─────────────────────────────────────────────────────────────────────────────
def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS ohlcv (
        symbol TEXT, timeframe TEXT, timestamp TEXT,
        open REAL, high REAL, low REAL, close REAL, volume REAL,
        PRIMARY KEY (symbol, timeframe, timestamp))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sentiment (
        date TEXT PRIMARY KEY, value INTEGER, classification TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS funding (
        symbol TEXT, timestamp TEXT, rate REAL,
        PRIMARY KEY (symbol, timestamp))""")
    conn.commit()
    return conn


def _db_write_ohlcv(symbol: str, timeframe: str, df: pd.DataFrame):
    conn = _get_conn()
    rows = [(symbol, timeframe, str(ts),
             row.open, row.high, row.low, row.close, row.volume)
            for ts, row in df.iterrows()]
    conn.executemany(
        "INSERT OR REPLACE INTO ohlcv VALUES (?,?,?,?,?,?,?,?)", rows)
    conn.commit(); conn.close()


def _db_read_ohlcv(symbol: str, timeframe: str) -> pd.DataFrame:
    conn = _get_conn()
    df = pd.read_sql(
        "SELECT * FROM ohlcv WHERE symbol=? AND timeframe=? ORDER BY timestamp",
        conn, params=(symbol, timeframe))
    conn.close()
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.set_index("timestamp", inplace=True)
    df.drop(columns=["symbol","timeframe"], inplace=True)
    return df.astype(float)


# ─────────────────────────────────────────────────────────────────────────────
#  OHLCV from Binance
# ─────────────────────────────────────────────────────────────────────────────
def fetch_data(
    symbol:    str = "BTC/USDT",
    timeframe: str = "1d",
    limit:     int = 1000,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch OHLCV. Checks SQLite first; only calls Binance if data is missing
    or stale (last candle > 2 hours old for intraday, 1 day for daily).
    """
    cached = _db_read_ohlcv(symbol, timeframe)

    if not cached.empty and not force_refresh:
        # Check staleness
        last_ts   = cached.index[-1]
        threshold = timedelta(hours=2) if timeframe in ("1h","4h") else timedelta(days=1)
        if datetime.utcnow() - last_ts.to_pydatetime().replace(tzinfo=None) < threshold:
            return cached

    # CSV fallback (legacy compatibility)
    safe   = symbol.replace("/","_")
    csv_path = os.path.join(DATA_DIR, f"{safe}_{timeframe}_{limit}.csv")
    if os.path.exists(csv_path) and not force_refresh:
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        _db_write_ohlcv(symbol, timeframe, df)
        return df

    print(f"[api] Fetching {symbol} {timeframe} …")
    try:
        exchange = ccxt.binance({"enableRateLimit": True})
        raw = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        df  = pd.DataFrame(raw, columns=["timestamp","open","high","low","close","volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df = df.astype(float)
        _db_write_ohlcv(symbol, timeframe, df)
        df.to_csv(csv_path)
        print(f"[api] Saved {len(df)} rows → SQLite + {csv_path}")
        return df
    except Exception as e:
        if not cached.empty:
            print(f"[warn] API failed ({e}), using cached data")
            return cached
        raise


# ─────────────────────────────────────────────────────────────────────────────
#  Fear & Greed Index
# ─────────────────────────────────────────────────────────────────────────────
def fetch_fear_greed(limit: int = 365) -> pd.DataFrame:
    """
    Fetch Crypto Fear & Greed Index from alternative.me (free, no key needed).
    Returns DataFrame indexed by date with columns: value (0-100), classification.
    0-24 = Extreme Fear, 25-49 = Fear, 50-74 = Greed, 75-100 = Extreme Greed
    """
    conn = _get_conn()
    cached = pd.read_sql("SELECT * FROM sentiment ORDER BY date", conn)
    conn.close()

    if len(cached) >= limit - 5:
        cached["date"] = pd.to_datetime(cached["date"])
        cached.set_index("date", inplace=True)
        return cached

    try:
        url  = f"https://api.alternative.me/fng/?limit={limit}&format=json"
        resp = requests.get(url, timeout=10)
        data = resp.json()["data"]
        df   = pd.DataFrame(data)
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(int), unit="s")
        df.rename(columns={"timestamp":"date","value":"value",
                            "value_classification":"classification"}, inplace=True)
        df["value"] = df["value"].astype(int)
        df.set_index("date", inplace=True)
        df = df[["value","classification"]].sort_index()

        conn = _get_conn()
        rows = [(str(idx.date()), int(row["value"]), row["classification"])
                for idx, row in df.iterrows()]
        conn.executemany("INSERT OR REPLACE INTO sentiment VALUES (?,?,?)", rows)
        conn.commit(); conn.close()
        return df
    except Exception as e:
        print(f"[warn] Fear & Greed API failed: {e}")
        return pd.DataFrame(columns=["value","classification"])


# ─────────────────────────────────────────────────────────────────────────────
#  Funding Rate (Binance perpetuals)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_funding_rate(symbol: str = "BTC/USDT", limit: int = 500) -> pd.Series:
    """
    Fetch historical funding rates from Binance perpetuals.
    Positive funding = longs pay shorts (crowded long = contrarian bearish signal).
    Negative funding = shorts pay longs (crowded short = contrarian bullish signal).
    """
    perp_symbol = symbol.replace("/USDT", "/USDT:USDT")
    try:
        exchange = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
        raw      = exchange.fetch_funding_rate_history(perp_symbol, limit=limit)
        df       = pd.DataFrame(raw)
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("datetime", inplace=True)
        series = df["fundingRate"].astype(float)

        conn = _get_conn()
        rows = [(symbol, str(ts), float(v)) for ts, v in series.items()]
        conn.executemany("INSERT OR REPLACE INTO funding VALUES (?,?,?)", rows)
        conn.commit(); conn.close()
        return series
    except Exception as e:
        print(f"[warn] Funding rate fetch failed: {e}")
        return pd.Series(dtype=float, name="fundingRate")