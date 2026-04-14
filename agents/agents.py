"""
agents.py — Four-agent AI system.

Agent 1 — Strategy Generator  : Suggests improvements from metrics + history
Agent 2 — Backtester          : Runs full pipeline (wraps core/)
Agent 3 — Evaluator           : Explains results, flags overfitting via PSR
Agent 4 — NL Interpreter      : Parses free-text → strategy parameters
                                 e.g. "test RSI 9 with tight stops on ETH"

Memory: Plain JSON (no embeddings — works on all OpenAI plans).
"""
import os, json, re
from openai import OpenAI

try:
    from dotenv import load_dotenv
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    load_dotenv(os.path.join(_root, ".env"))
except ImportError:
    pass

_DATA_DIR   = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
MEMORY_FILE = os.path.join(_DATA_DIR, "strategy_memory.json")
MAX_MEMORY  = 30

def _get_client(): return OpenAI(api_key=os.getenv("OPENAI_API_KEY",""))
def _get_model():  return os.getenv("OPENAI_MODEL", "gpt-4.1-nano-2025-04-14")
def _has_key():    return bool(os.getenv("OPENAI_API_KEY",""))


# ─── Memory ───────────────────────────────────────────────────────────────────
def _load_memory():
    if os.path.exists(MEMORY_FILE):
        try: return json.load(open(MEMORY_FILE))
        except: pass
    return []

def _save_memory(records):
    os.makedirs(_DATA_DIR, exist_ok=True)
    json.dump(records[-MAX_MEMORY:], open(MEMORY_FILE,"w"), indent=2)

def store_strategy(desc, metrics):
    safe = {k:v for k,v in metrics.items()
            if k not in ("equity_curve","trades","roll_sharpe","bnh_curve")}
    records = _load_memory()
    records.append({"strategy": desc, "metrics": safe})
    _save_memory(records)

def retrieve_similar_strategies(symbol, k=5):
    records = _load_memory()
    coin    = symbol.split("/")[0]
    filtered= [r for r in records if coin in r.get("strategy","")]
    return (filtered or records)[-k:]


# ─── Agent 2: Backtester ──────────────────────────────────────────────────────
def agent_backtester(
    symbol, entry, exit_, method,
    strategy="rsi",
    stop_loss_pct=None, take_profit_pct=None,
    use_atr_stop=False, atr_multiplier=2.0,
    sizing="full",
    regime_method="none",
    initial_capital=1000.0,
) -> dict:
    from core.data_fetcher import fetch_data
    from core.signals      import generate_signals
    from core.backtester   import backtest
    from core.metrics      import performance_metrics
    from core.regime       import detect_regime, add_regime_to_signals

    df  = fetch_data(symbol)
    df  = generate_signals(df, strategy=strategy,
                           entry_threshold=entry, exit_threshold=exit_,
                           method=method)
    if regime_method != "none":
        regime = detect_regime(df, method=regime_method)
        df     = add_regime_to_signals(df, regime)

    res = backtest(df, initial_capital=initial_capital,
                   stop_loss_pct=stop_loss_pct,
                   take_profit_pct=take_profit_pct,
                   use_atr_stop=use_atr_stop,
                   atr_multiplier=atr_multiplier,
                   sizing=sizing)
    m   = performance_metrics(res, initial_capital)
    m["equity_curve"] = res.equity_curve
    m["bnh_curve"]    = res.bnh_curve
    m["trades"]       = res.trades
    return m


# ─── Agent 1: Strategy Generator ─────────────────────────────────────────────
def agent_strategy_generator(metrics, symbol):
    if not _has_key(): return "⚠️ Add OPENAI_API_KEY to .env"
    history = retrieve_similar_strategies(symbol, k=5)
    safe    = {k:v for k,v in metrics.items()
               if k not in ("equity_curve","trades","roll_sharpe","bnh_curve")}
    prompt  = f"""You are a quantitative trading strategist.

Backtest results for {symbol}:
{json.dumps(safe, indent=2)}

Past strategies from memory:
{json.dumps(history, indent=2) if history else "None yet."}

Suggest ONE concrete improvement. Include exact parameter values,
the expected impact on Sharpe/drawdown, and any risks. 3-5 sentences."""

    r = _get_client().chat.completions.create(
        model=_get_model(), temperature=0.7, max_tokens=350,
        messages=[{"role":"user","content":prompt}])
    return r.choices[0].message.content


# ─── Agent 3: Evaluator ───────────────────────────────────────────────────────
def agent_evaluator(metrics, symbol, method):
    if not _has_key(): return "⚠️ Add OPENAI_API_KEY to .env"
    safe = {k:v for k,v in metrics.items()
            if k not in ("equity_curve","trades","roll_sharpe","bnh_curve")}

    psr  = safe.get("psr", 50)
    overfit_risk = "HIGH" if psr < 60 else ("MEDIUM" if psr < 75 else "LOW")

    prompt = f"""You are a senior quant risk analyst.

Asset: {symbol} | Method: {method}
Metrics: {json.dumps(safe, indent=2)}

Probabilistic Sharpe Ratio (PSR) = {psr}% → Overfitting risk: {overfit_risk}
PSR < 60% = likely overfitted (Sharpe is probably noise)
PSR > 75% = statistically meaningful Sharpe

Respond with exactly 4 numbered points:
1. Plain-English summary (2 sentences)
2. Overfitting assessment — reference the PSR value specifically
3. One actionable improvement
4. Rating: Poor / Fair / Good / Excellent + one-line reason

Be direct. No padding."""

    r = _get_client().chat.completions.create(
        model=_get_model(), temperature=0.3, max_tokens=400,
        messages=[{"role":"user","content":prompt}])
    return r.choices[0].message.content


# ─── Agent 4: Natural Language → Parameters ──────────────────────────────────
def agent_nl_to_params(user_text: str) -> dict:
    """
    Parse free-text strategy description into structured parameters.
    e.g. "test RSI 9 with 8% stop-loss on ETH, wilder method"
    → {"symbol":"ETH/USDT","rsi_period":9,"stop_loss_pct":0.08,"method":"wilder",...}
    """
    if not _has_key():
        return {"error": "⚠️ Add OPENAI_API_KEY to .env"}

    prompt = f"""Parse this trading strategy description into JSON parameters.

Input: "{user_text}"

Return ONLY valid JSON with these keys (use defaults if not mentioned):
{{
  "symbol":          "BTC/USDT",     // BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT
  "strategy":        "rsi",          // rsi, macd, bb, ema_cross, combined
  "method":          "wilder",       // wilder or sma
  "rsi_period":      14,             // integer 5-30
  "entry_threshold": 70,             // integer 55-90
  "exit_threshold":  30,             // integer 10-45
  "stop_loss_pct":   null,           // float 0.03-0.20 or null
  "take_profit_pct": null,           // float 0.05-0.50 or null
  "use_atr_stop":    false,          // bool
  "atr_multiplier":  2.0,            // float 1.0-4.0
  "sizing":          "full",         // full, half, kelly
  "regime_method":   "none"          // none, ma200, adx, volatility, composite
}}

Return ONLY the JSON object, no explanation, no markdown."""

    r = _get_client().chat.completions.create(
        model=_get_model(), temperature=0.1, max_tokens=300,
        messages=[{"role":"user","content":prompt}])
    text = r.choices[0].message.content.strip()
    # Strip markdown fences if present
    text = re.sub(r"```[a-z]*\n?", "", text).strip().rstrip("`")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"error": f"Could not parse AI response: {text[:200]}"}


# ─── AI Chat ──────────────────────────────────────────────────────────────────
def ai_chat(question, context):
    if not _has_key(): return "⚠️ Add OPENAI_API_KEY to .env"
    safe = {k:v for k,v in context.items()
            if k not in ("equity_curve","trades","roll_sharpe","bnh_curve")}
    r = _get_client().chat.completions.create(
        model=_get_model(), temperature=0.4, max_tokens=450,
        messages=[
            {"role":"system","content":f"You are CryptoMind AI quant analyst. Backtest context:\n{json.dumps(safe,indent=2)}\nAnswer concisely and expertly."},
            {"role":"user","content":question}])
    return r.choices[0].message.content