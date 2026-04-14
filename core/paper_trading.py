"""
paper_trading.py — Live paper trading simulation.

Uses Binance WebSocket (via ccxt) to stream real prices and simulate
trades in real time with zero real money at risk.

Features:
  - Live price feed via REST polling (no WebSocket dependency)
  - Real-time RSI calculation on rolling window
  - Signal detection and simulated order execution
  - P&L tracking and position management
  - State saved to SQLite so it survives restarts
"""
import os, time, json, sqlite3
import pandas as pd
import numpy as np
from datetime import datetime
from core.data_fetcher import fetch_data, DB_PATH
from core.indicators   import compute_rsi


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS paper_trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        symbol TEXT, side TEXT, price REAL, qty REAL,
        timestamp TEXT, pnl REAL, status TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS paper_state (
        symbol TEXT PRIMARY KEY, position REAL, entry_price REAL,
        equity REAL, last_rsi REAL, last_update TEXT)""")
    conn.commit()
    return conn


class PaperTrader:
    """
    Simulates live trading on real prices without real money.
    Polls Binance every minute to get the latest price,
    computes RSI on rolling window, fires signals.
    """
    def __init__(
        self,
        symbol:          str   = "BTC/USDT",
        initial_capital: float = 1000.0,
        entry_threshold: float = 70.0,
        exit_threshold:  float = 30.0,
        rsi_period:      int   = 14,
        stop_loss_pct:   float = 0.08,
    ):
        self.symbol          = symbol
        self.initial_capital = initial_capital
        self.equity          = initial_capital
        self.entry_threshold = entry_threshold
        self.exit_threshold  = exit_threshold
        self.rsi_period      = rsi_period
        self.stop_loss_pct   = stop_loss_pct
        self.position        = 0.0
        self.entry_price     = 0.0
        self.stop_price      = None
        self.log             = []
        self._load_state()

    def _load_state(self):
        conn = _get_conn()
        row  = conn.execute("SELECT * FROM paper_state WHERE symbol=?",
                             (self.symbol,)).fetchone()
        if row:
            _, self.position, self.entry_price, self.equity, _, _ = row
        conn.close()

    def _save_state(self, rsi: float):
        conn = _get_conn()
        conn.execute("""INSERT OR REPLACE INTO paper_state
                        VALUES (?,?,?,?,?,?)""",
                     (self.symbol, self.position, self.entry_price,
                      self.equity, rsi, datetime.utcnow().isoformat()))
        conn.commit(); conn.close()

    def _get_live_price(self) -> float:
        """Fetch latest close price via REST."""
        import ccxt
        exchange = ccxt.binance({"enableRateLimit": True})
        ticker   = exchange.fetch_ticker(self.symbol)
        return float(ticker["last"])

    def _compute_live_rsi(self) -> float:
        """Get rolling RSI using recent daily candles."""
        df  = fetch_data(self.symbol, timeframe="1d", limit=self.rsi_period + 10)
        rsi = compute_rsi(df["close"], period=self.rsi_period, method="wilder")
        return float(rsi.dropna().iloc[-1])

    def tick(self) -> dict:
        """
        One tick: get price, compute RSI, check signals, return status dict.
        Call this in a loop (every minute for live, or simulate with historical data).
        """
        try:
            price = self._get_live_price()
            rsi   = self._compute_live_rsi()
        except Exception as e:
            return {"error": str(e), "symbol": self.symbol}

        signal   = None
        pnl      = 0.0
        action   = "hold"

        # Stop-loss check
        if self.position > 0 and self.stop_price and price <= self.stop_price:
            pnl    = self.position * price - self.equity
            self.equity += pnl
            self.position = 0.0
            action = "stop_loss"
            signal = -1
            self._log_trade("SELL", price, pnl, "stop_loss")

        # Entry signal
        elif self.position == 0 and rsi >= self.entry_threshold:
            self.position    = self.equity / price
            self.entry_price = price
            self.stop_price  = price * (1 - self.stop_loss_pct)
            action = "buy"
            signal = 1
            self._log_trade("BUY", price, 0.0, "signal")

        # Exit signal
        elif self.position > 0 and rsi <= self.exit_threshold:
            pnl    = self.position * price - self.equity
            self.equity += pnl
            self.position = 0.0
            self.stop_price = None
            action = "sell"
            signal = -1
            self._log_trade("SELL", price, pnl, "signal")

        unrealised = self.position * price - self.equity if self.position > 0 else 0
        self._save_state(rsi)

        return {
            "timestamp":   datetime.utcnow().isoformat(),
            "symbol":      self.symbol,
            "price":       round(price, 2),
            "rsi":         round(rsi, 2),
            "position":    round(self.position, 6),
            "equity":      round(self.equity, 2),
            "unrealised":  round(unrealised, 2),
            "total_value": round(self.equity + max(unrealised, 0), 2),
            "action":      action,
            "pnl":         round(pnl, 2),
        }

    def _log_trade(self, side: str, price: float, pnl: float, status: str):
        conn = _get_conn()
        qty  = self.equity / price if side == "BUY" else self.position
        conn.execute("INSERT INTO paper_trades (symbol,side,price,qty,timestamp,pnl,status) VALUES (?,?,?,?,?,?,?)",
                     (self.symbol, side, price, qty,
                      datetime.utcnow().isoformat(), pnl, status))
        conn.commit(); conn.close()
        self.log.append({"side": side, "price": price, "pnl": pnl,
                          "time": datetime.utcnow().isoformat()})

    def get_trade_history(self) -> pd.DataFrame:
        conn = _get_conn()
        df   = pd.read_sql("SELECT * FROM paper_trades WHERE symbol=? ORDER BY timestamp",
                           conn, params=(self.symbol,))
        conn.close()
        return df

    def reset(self):
        """Reset paper trading state."""
        self.equity = self.initial_capital
        self.position = 0.0
        self.entry_price = 0.0
        self.stop_price  = None
        conn = _get_conn()
        conn.execute("DELETE FROM paper_state WHERE symbol=?", (self.symbol,))
        conn.execute("DELETE FROM paper_trades WHERE symbol=?", (self.symbol,))
        conn.commit(); conn.close()