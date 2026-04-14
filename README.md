# CryptoMind AI — Quantitative Crypto Backtesting System

## Overview

CryptoMind AI is a quantitative research and backtesting platform designed for evaluating and optimizing cryptocurrency trading strategies using historical market data. The system integrates traditional financial backtesting techniques with AI-assisted strategy analysis to simulate institutional-grade trading workflows.

It focuses on realistic execution, risk-aware evaluation, and robustness through validation techniques such as walk-forward testing and regime filtering.

---

## Objectives

* Build a modular and extensible backtesting engine
* Ensure realistic performance evaluation (fees, slippage, no look-ahead bias)
* Integrate AI for strategy interpretation and improvement
* Prevent overfitting through validation techniques
* Provide an interactive dashboard for analysis

---

## System Architecture

```
                ┌────────────────────┐
                │   Market Data      │
                │ (Binance / Cache) │
                └─────────┬──────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Indicators       │
                │ (RSI, EMA, etc.)   │
                └─────────┬──────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Signal Engine    │
                │ (Buy / Sell Logic) │
                └─────────┬──────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Backtester       │
                │ (Trades, Costs)    │
                └─────────┬──────────┘
                          │
                          ▼
                ┌────────────────────┐
                │   Metrics Engine   │
                │ (Sharpe, CAGR, DD) │
                └─────────┬──────────┘
                          │
          ┌───────────────┴───────────────┐
          ▼                               ▼
┌────────────────────┐        ┌────────────────────┐
│   AI Agents        │        │   Streamlit UI     │
│ Strategy Analysis  │        │ Visualization      │
└────────────────────┘        └────────────────────┘
```

---

## Core Features

### 1. Strategy Engine

* RSI-based trading strategies (SMA and Wilder variants)
* Multi-indicator support (extensible to EMA, MACD, Bollinger Bands)
* Configurable entry and exit thresholds
* Signal shifting to eliminate look-ahead bias

### 2. Backtesting Engine

* Historical simulation using OHLCV data
* Trade execution with:

  * Taker fees
  * Slippage
* Equity curve generation
* Trade logging

### 3. Performance Metrics

* CAGR (Compound Annual Growth Rate)
* Sharpe Ratio
* Maximum Drawdown
* Win Rate
* Average Trade Return

### 4. Validation Layer

* Walk-forward validation (out-of-sample testing)
* Rolling performance evaluation
* Prevention of overfitting

### 5. Market Regime Detection

* Trend detection using moving averages
* Volatility estimation
* Regime classification:

  * Bull (low/high volatility)
  * Bear

### 6. AI Integration

* Strategy evaluation using language models
* Performance interpretation
* Parameter improvement suggestions
* Lightweight strategy memory (JSON-based)

### 7. Visualization Dashboard

* Interactive Streamlit interface
* Equity curve visualization
* Strategy configuration controls
* Parameter experimentation

---

## Project Structure

```
crypto_ai_backtest/
│
├── app.py                     # Streamlit dashboard
├── run_backtest.py            # CLI runner
├── requirements.txt
├── .env.example
│
├── core/
│   ├── data_fetcher.py        # Binance API + caching
│   ├── indicators.py          # RSI and technical indicators
│   ├── signals.py             # Trading signal generation
│   ├── backtester.py          # Execution engine
│   ├── metrics.py             # Performance calculations
│   ├── walk_forward.py        # Walk-forward validation
│   ├── regime.py              # Market regime detection
│   └── paper_trading.py       # Live simulation (paper trading)
│
├── agents/
│   └── agents.py              # AI agents (analysis + suggestions)
│
├── data/                      # Cached datasets
├── output/                    # Charts and outputs
```

---

## Strategy Logic

| Component     | Description                       |
| ------------- | --------------------------------- |
| Indicator     | RSI (Relative Strength Index)     |
| Entry Signal  | RSI crosses above threshold       |
| Exit Signal   | RSI crosses below threshold       |
| Data Handling | Uses previous candle (`shift(1)`) |
| Bias Control  | Eliminates look-ahead bias        |

---

## Performance Metrics

| Metric       | Meaning                         |
| ------------ | ------------------------------- |
| CAGR         | Annualized return over time     |
| Sharpe Ratio | Return per unit risk            |
| Max Drawdown | Largest equity decline          |
| Win Rate     | Percentage of profitable trades |
| Avg PnL      | Average profit per trade        |

---

## Example Results

| Metric       | Value                   |
| ------------ | ----------------------- |
| Final Equity | ~1993                   |
| CAGR         | ~28–38%                 |
| Sharpe Ratio | ~0.88–1.14              |
| Max Drawdown | ~-40%                   |
| Total Trades | Low (needs improvement) |

---

## Installation

### 1. Clone Repository

```
git clone https://github.com/lavanya0505/crypto-ai-backtester.git
cd crypto-ai-backtester
```

### 2. Create Virtual Environment

```
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```
./venv/bin/python -m pip install -r requirements.txt
```

### 4. Configure Environment (Optional)

```
OPENAI_API_KEY=your_api_key
```

---

## Usage

### Run Backtest (CLI)

```
./venv/bin/python run_backtest.py
```

### Launch Dashboard

```
./venv/bin/streamlit run app.py
```

---

## Key Design Decisions

* Modular architecture for extensibility
* Separation of concerns (data, signals, execution, metrics)
* Realistic trading assumptions (fees, slippage)
* Lightweight memory instead of vector databases
* Avoidance of overfitting through validation

---

## Limitations

* Limited number of trades in current strategy
* Single-asset focus (BTC/ETH)
* No portfolio-level optimization
* No live trading execution (paper trading only)

---

## Future Work

* Multi-asset portfolio backtesting
* Reinforcement learning for strategy optimization
* Natural language to strategy execution
* Live trading integration with exchange APIs
* Advanced risk metrics (Probabilistic Sharpe Ratio)
* On-chain and sentiment data integration

---

## Disclaimer

This project is intended for educational and research purposes only. It does not constitute financial advice or trading recommendations.
