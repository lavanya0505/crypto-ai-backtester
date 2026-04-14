"""
app.py — CryptoMind AI v3.0  ·  Full 5-Star Production Dashboard

All upgrades active:
  ✓ 5 strategies: RSI · MACD · Bollinger · EMA Cross · Combined
  ✓ Stop-loss (fixed % or ATR-based) + Take-profit
  ✓ Position sizing: Full / Half / Kelly criterion
  ✓ Regime filter: MA200 · ADX · Volatility · Composite
  ✓ Walk-forward validation (in-sample vs out-of-sample)
  ✓ Full metrics: Sortino · Calmar · PSR · Alpha · Beta
  ✓ Rolling Sharpe chart
  ✓ Fear & Greed sentiment overlay
  ✓ Multi-asset comparison with correlation matrix
  ✓ Strategy Leaderboard (persistent)
  ✓ Monte Carlo simulation
  ✓ Paper trading dashboard (live prices)
  ✓ Natural Language → backtest (Agent 4)
  ✓ AI Chat with backtest context
  ✓ CSV export trades + metrics

Run: streamlit run app.py
"""
import os, sys, json, io, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from agents.agents import (
    agent_backtester, agent_strategy_generator, agent_evaluator,
    agent_nl_to_params, ai_chat, store_strategy, retrieve_similar_strategies,
)

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(page_title="CryptoMind AI v3", page_icon="⬡",
                   layout="wide", initial_sidebar_state="expanded")

# ── Design tokens ──────────────────────────────────────────────────────────
AMBER="#F5A623"; AMBER2="#FFD166"; GREEN="#06D6A0"; RED="#EF476F"
BLUE="#118AB2"; BG="#080A0F"; BG2="#0E1117"; BG3="#161B27"
BORDER="#1E2535"; MUTED="#4A5568"; TEXT="#E8DCC8"; PURPLE="#9B59B6"

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=IBM+Plex+Mono:wght@400;600&display=swap');
html,body,[class*="css"],.stApp{{background:{BG}!important;color:{TEXT};font-family:'Syne',sans-serif;}}
[data-testid="stSidebar"]{{background:{BG2}!important;border-right:1px solid {BORDER};}}
.kpi{{background:{BG3};border:1px solid {BORDER};border-top:2px solid {AMBER};border-radius:4px;padding:16px 12px 12px;text-align:center;}}
.kpi-val{{font-family:'IBM Plex Mono',monospace;font-size:1.5rem;font-weight:600;color:{AMBER};line-height:1;}}
.kpi-val.pos{{color:{GREEN};}} .kpi-val.neg{{color:{RED};}} .kpi-val.muted{{color:{MUTED};}}
.kpi-lbl{{font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:{MUTED};text-transform:uppercase;letter-spacing:2px;margin-top:5px;}}
.sec{{font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:{AMBER};text-transform:uppercase;letter-spacing:3px;border-bottom:1px solid {BORDER};padding-bottom:5px;margin:20px 0 14px;}}
.agent-box{{background:{BG3};border-left:3px solid {AMBER};border-radius:0 6px 6px 0;padding:18px 22px;font-size:0.88rem;line-height:1.75;color:{TEXT};white-space:pre-wrap;}}
.nl-box{{background:{BG3};border:1px solid {AMBER};border-radius:6px;padding:14px 18px;font-family:'IBM Plex Mono',monospace;font-size:0.8rem;color:{AMBER};}}
.chat-u{{background:{BG3};border:1px solid {BORDER};border-radius:12px 12px 2px 12px;padding:10px 14px;margin:6px 0;font-size:0.88rem;max-width:80%;margin-left:auto;}}
.chat-a{{background:rgba(245,166,35,.07);border:1px solid rgba(245,166,35,.2);border-radius:2px 12px 12px 12px;padding:10px 14px;margin:6px 0;font-size:0.88rem;max-width:90%;line-height:1.6;}}
.ticker{{font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:{MUTED};border-bottom:1px solid {BORDER};padding:5px 0;margin-bottom:16px;}}
.badge{{display:inline-block;padding:2px 8px;border-radius:3px;font-family:'IBM Plex Mono',monospace;font-size:0.65rem;font-weight:600;}}
.badge-green{{background:rgba(6,214,160,.15);color:{GREEN};border:1px solid rgba(6,214,160,.3);}}
.badge-red{{background:rgba(239,71,111,.15);color:{RED};border:1px solid rgba(239,71,111,.3);}}
.badge-amber{{background:rgba(245,166,35,.15);color:{AMBER};border:1px solid rgba(245,166,35,.3);}}
.stButton>button{{background:{AMBER}!important;color:#000!important;font-family:'IBM Plex Mono',monospace!important;font-weight:600!important;font-size:0.75rem!important;letter-spacing:1px!important;border:none!important;border-radius:3px!important;transition:all .15s!important;}}
.stButton>button:hover{{background:{AMBER2}!important;transform:translateY(-1px)!important;box-shadow:0 4px 16px rgba(245,166,35,.3)!important;}}
#MainMenu,footer,header{{visibility:hidden;}}
</style>""", unsafe_allow_html=True)

# ── Helpers ────────────────────────────────────────────────────────────────
def dfig(w=13,h=4):
    fig,ax=plt.subplots(figsize=(w,h)); fig.patch.set_facecolor(BG); ax.set_facecolor(BG3)
    ax.tick_params(colors=MUTED,labelsize=7)
    for s in ax.spines.values(): s.set_edgecolor(BORDER)
    ax.grid(True,color=BORDER,linewidth=0.4,linestyle="--",alpha=0.5)
    return fig,ax

def dfig2(w=13,rows=2,h_ratios=None):
    fig,axes=plt.subplots(rows,1,figsize=(w,h_ratios[0]+h_ratios[1] if h_ratios else rows*3),
                          gridspec_kw={"height_ratios":h_ratios} if h_ratios else None,sharex=True)
    fig.patch.set_facecolor(BG); fig.subplots_adjust(hspace=0.05)
    for ax in axes:
        ax.set_facecolor(BG3); ax.tick_params(colors=MUTED,labelsize=7)
        for s in ax.spines.values(): s.set_edgecolor(BORDER)
        ax.grid(True,color=BORDER,linewidth=0.4,linestyle="--",alpha=0.5)
    return fig,axes

def kpi(col,label,val,css=""):
    with col: st.markdown(f'<div class="kpi"><div class="kpi-val {css}">{val}</div><div class="kpi-lbl">{label}</div></div>',unsafe_allow_html=True)

def kpi_css(key,v):
    if key in("cagr","win_rate","alpha","total_return") and isinstance(v,(int,float)):
        return "pos" if v>0 else "neg"
    if key=="max_drawdown" and isinstance(v,(int,float)): return "neg" if v<-20 else ""
    if key=="sharpe" and isinstance(v,(int,float)): return "pos" if v>1 else ("neg" if v<0 else "")
    return ""

def monte_carlo(rets, n=200, days=365, cap=1000):
    r=rets.dropna().values; paths=np.zeros((n,days)); paths[:,0]=cap
    for d in range(1,days): paths[:,d]=paths[:,d-1]*(1+np.random.choice(r,n,replace=True))
    return paths

LB=os.path.join(os.path.dirname(__file__),"data","leaderboard.json")
def lb_load():
    if os.path.exists(LB):
        try: return json.load(open(LB))
        except: pass
    return []
def lb_save(e):
    os.makedirs(os.path.dirname(LB),exist_ok=True)
    rows=lb_load(); rows.append(e); rows.sort(key=lambda x:x.get("sharpe",0),reverse=True)
    json.dump(rows[:50],open(LB,"w"),indent=2)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f'<div style="padding:10px 0 6px;"><div style="font-family:IBM Plex Mono,monospace;font-size:1rem;color:{AMBER};letter-spacing:2px;font-weight:600;">⬡ CRYPTOMIND AI v3</div><div style="font-family:IBM Plex Mono,monospace;font-size:0.58rem;color:{MUTED};letter-spacing:3px;">PRODUCTION BACKTESTING TERMINAL</div></div>',unsafe_allow_html=True)
    st.divider()

    # Mode
    mode = st.radio("Mode", ["Single","Multi-Asset","NL Strategy"], horizontal=True)
    if mode == "Single":
        symbol  = st.selectbox("Asset", ["BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT","XRP/USDT","ADA/USDT"])
        symbols = [symbol]
    elif mode == "Multi-Asset":
        symbols = st.multiselect("Assets", ["BTC/USDT","ETH/USDT","SOL/USDT","BNB/USDT"], default=["BTC/USDT","ETH/USDT"])
        symbol  = symbols[0] if symbols else "BTC/USDT"
    else:
        symbol  = "BTC/USDT"; symbols = [symbol]

    st.divider()
    # Strategy
    strategy = st.selectbox("Strategy", ["rsi","macd","bb","ema_cross","combined"],
                             format_func=lambda x: {"rsi":"RSI Crossover","macd":"MACD","bb":"Bollinger Bands",
                                                    "ema_cross":"EMA Crossover","combined":"RSI + MACD Combined"}[x])
    method   = st.radio("RSI Method", ["wilder","sma"], horizontal=True)
    if strategy in ("rsi","combined"):
        entry_thresh = st.slider("Entry Threshold (RSI >)", 55, 85, 70)
        exit_thresh  = st.slider("Exit Threshold  (RSI <)", 10, 45, 30)
    else:
        entry_thresh, exit_thresh = 70, 30

    st.divider()
    # Risk controls
    st.markdown(f'<div style="font-family:IBM Plex Mono,monospace;font-size:0.62rem;color:{AMBER};letter-spacing:2px;">RISK CONTROLS</div>',unsafe_allow_html=True)
    use_sl   = st.checkbox("Stop-Loss", value=False)
    sl_pct   = st.slider("Stop-Loss %", 2, 25, 8) / 100 if use_sl else None
    use_atr  = st.checkbox("ATR-Based Stop", value=False) if use_sl else False
    atr_mult = st.slider("ATR Multiplier", 1.0, 4.0, 2.0, 0.5) if use_atr else 2.0
    use_tp   = st.checkbox("Take-Profit", value=False)
    tp_pct   = st.slider("Take-Profit %", 5, 50, 20) / 100 if use_tp else None
    sizing   = st.selectbox("Position Sizing", ["full","half","kelly"],
                             format_func=lambda x:{"full":"100% Full","half":"50% Half","kelly":"Kelly Criterion"}[x])

    st.divider()
    regime_method = st.selectbox("Regime Filter",
                                  ["none","ma200","adx","volatility","composite"],
                                  format_func=lambda x:{"none":"No Filter","ma200":"MA-200 Bull Filter",
                                                        "adx":"ADX Trend Filter","volatility":"Volatility Filter",
                                                        "composite":"All Filters Combined"}[x])

    st.divider()
    initial_cap = st.number_input("Capital ($)", 100, 100_000, 1000, step=100)
    oai = st.text_input("OpenAI API Key", type="password", value=os.getenv("OPENAI_API_KEY",""))
    if oai: os.environ["OPENAI_API_KEY"] = oai

    run_btn    = st.button("▶  RUN BACKTEST", use_container_width=True)
    run_wf     = st.checkbox("Walk-Forward Test", value=False)
    run_mc     = st.checkbox("Monte Carlo", value=True)
    run_heat   = st.checkbox("Heatmap", value=False)
    show_fg    = st.checkbox("Show Fear & Greed", value=False)

# ── Ticker bar ─────────────────────────────────────────────────────────────
now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
sl_badge  = f"SL:{int(sl_pct*100)}%" if sl_pct else "NO-SL"
tp_badge  = f"TP:{int(tp_pct*100)}%" if tp_pct else "NO-TP"
st.markdown(f'<div class="ticker">⬡ CRYPTOMIND AI v3  ·  {now}  ·  {strategy.upper()}  ·  {sl_badge}  ·  {tp_badge}  ·  {sizing.upper()}  ·  REGIME:{regime_method.upper()}</div>',unsafe_allow_html=True)

# ── Tabs ────────────────────────────────────────────────────────────────────
t_bt,t_wf,t_mc,t_heat,t_corr,t_lb,t_chat,t_paper = st.tabs([
    "📈 BACKTEST","🔄 WALK-FORWARD","🎲 MONTE CARLO",
    "🔥 HEATMAP","📊 CORRELATION","🏆 LEADERBOARD",
    "🤖 AI CHAT","📡 PAPER TRADE"])

# ══════════════════ BACKTEST TAB ═══════════════════════════════════════════
with t_bt:
    if not run_btn:
        st.markdown(f"""<div style="text-align:center;padding:50px 20px;">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:3rem;color:{AMBER};letter-spacing:-2px;">CRYPTOMIND AI v3</div>
          <div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:{MUTED};letter-spacing:4px;margin-top:6px;">PRODUCTION CRYPTO BACKTESTING TERMINAL</div>
          <div style="margin-top:36px;display:grid;grid-template-columns:repeat(4,1fr);gap:12px;max-width:800px;margin-left:auto;margin-right:auto;">
          {''.join(f'<div style="background:{BG3};border:1px solid {BORDER};border-top:2px solid {AMBER};padding:12px;border-radius:4px;font-family:IBM Plex Mono,monospace;font-size:0.65rem;color:{MUTED};">{t}</div>'
          for t in ["✦ 5 STRATEGIES<br>RSI·MACD·BB·EMA·Combined","✦ STOP-LOSS &amp; TP<br>Fixed % or ATR-based",
                    "✦ WALK-FORWARD<br>Anti-overfitting test","✦ POSITION SIZING<br>Full·Half·Kelly",
                    "✦ REGIME FILTER<br>MA200·ADX·Volatility","✦ PSR OVERFITTING<br>Probabilistic Sharpe",
                    "✦ FEAR &amp; GREED<br>Sentiment overlay","✦ NL → STRATEGY<br>Type to backtest"])}
          </div>
          <div style="margin-top:36px;font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:{MUTED};letter-spacing:2px;">← CONFIGURE SIDEBAR → PRESS RUN BACKTEST</div>
        </div>""",unsafe_allow_html=True)
        st.stop()

    # NL mode: parse text first
    if mode == "NL Strategy":
        nl_col, _ = st.columns([2,1])
        with nl_col:
            nl_input = st.text_input("Describe your strategy in plain English",
                placeholder='e.g. "Test RSI 9 with 8% stop-loss on ETH, wilder method"')
        if nl_input:
            with st.spinner("Agent 4 parsing your strategy …"):
                parsed = agent_nl_to_params(nl_input)
            if "error" not in parsed:
                st.markdown(f'<div class="nl-box">Parsed: {json.dumps(parsed, indent=2)}</div>',unsafe_allow_html=True)
                symbol       = parsed.get("symbol","BTC/USDT"); symbols=[symbol]
                strategy     = parsed.get("strategy","rsi")
                method       = parsed.get("method","wilder")
                entry_thresh = parsed.get("entry_threshold",70)
                exit_thresh  = parsed.get("exit_threshold",30)
                sl_pct       = parsed.get("stop_loss_pct")
                tp_pct       = parsed.get("take_profit_pct")
                use_atr      = parsed.get("use_atr_stop",False)
                atr_mult     = parsed.get("atr_multiplier",2.0)
                sizing       = parsed.get("sizing","full")
                regime_method= parsed.get("regime_method","none")
            else:
                st.error(parsed["error"])

    # Run backtests
    all_results = {}
    for sym in (symbols or ["BTC/USDT"]):
        with st.spinner(f"Backtesting {sym} …"):
            try:
                m = agent_backtester(sym, entry_thresh, exit_thresh, method,
                                     strategy=strategy,
                                     stop_loss_pct=sl_pct, take_profit_pct=tp_pct,
                                     use_atr_stop=use_atr, atr_multiplier=atr_mult,
                                     sizing=sizing, regime_method=regime_method,
                                     initial_capital=initial_cap)
                all_results[sym] = m
            except Exception as e:
                st.error(f"{sym}: {e}")

    if not all_results: st.stop()

    primary  = all_results[symbol]
    eq       = primary.pop("equity_curve")
    bnh      = primary.pop("bnh_curve")
    trades   = primary.pop("trades")
    roll_sh  = primary.pop("roll_sharpe", pd.Series(dtype=float))
    metrics  = primary

    # ── KPIs (12 cards, 2 rows) ────────────────────────────────────────────
    st.markdown(f'<div class="sec">PERFORMANCE — {symbol} · {strategy.upper()} · {method.upper()}</div>',unsafe_allow_html=True)

    row1 = st.columns(6)
    row2 = st.columns(6)
    kpis_r1 = [("final_equity",f"${metrics['final_equity']:,.0f}","FINAL EQUITY"),
               ("cagr",        f"{metrics['cagr']:+.1f}%",        "CAGR"),
               ("sharpe",      f"{metrics['sharpe']:.2f}",         "SHARPE"),
               ("sortino",     f"{metrics['sortino']:.2f}",        "SORTINO"),
               ("calmar",      f"{metrics['calmar']:.2f}",         "CALMAR"),
               ("max_drawdown",f"{metrics['max_drawdown']:.1f}%",  "MAX DRAWDOWN")]
    kpis_r2 = [("win_rate",      f"{metrics['win_rate']:.1f}%",       "WIN RATE"),
               ("profit_factor", f"{metrics['profit_factor']:.2f}",   "PROFIT FACTOR"),
               ("alpha",         f"{metrics['alpha']:+.1f}%",          "ALPHA vs B&H"),
               ("total_trades",  str(metrics['total_trades']),          "TRADES"),
               ("psr",           f"{metrics['psr']:.0f}%",             "PROB. SHARPE"),
               ("avg_hold_days", f"{metrics['avg_hold_days']:.0f}d",   "AVG HOLD")]
    for col,(key,val,lbl) in zip(row1,kpis_r1): kpi(col,lbl,val,kpi_css(key,metrics[key]))
    st.markdown("<br>",unsafe_allow_html=True)
    for col,(key,val,lbl) in zip(row2,kpis_r2): kpi(col,lbl,val,kpi_css(key,metrics[key]))
    st.markdown("<br>",unsafe_allow_html=True)

    # Trade result badges
    if trades:
        sl_count = sum(1 for t in trades if t.exit_reason=="stop_loss")
        tp_count = sum(1 for t in trades if t.exit_reason=="take_profit")
        sig_count= sum(1 for t in trades if t.exit_reason=="signal")
        st.markdown(
            f'<span class="badge badge-amber">Signal exits: {sig_count}</span> &nbsp;'
            f'<span class="badge badge-red">Stop-loss hits: {sl_count}</span> &nbsp;'
            f'<span class="badge badge-green">Take-profit hits: {tp_count}</span>',
            unsafe_allow_html=True)
        st.markdown("<br>",unsafe_allow_html=True)

    # ── Equity + Drawdown ─────────────────────────────────────────────────
    st.markdown(f'<div class="sec">EQUITY CURVE · DRAWDOWN · BENCHMARK</div>',unsafe_allow_html=True)
    fig,(ax1,ax2)=dfig2(13,2,[4,1.2])
    ax1.plot(eq.index, eq.values, color=AMBER, linewidth=1.5, zorder=3, label="Strategy")
    ax1.plot(bnh.index,bnh.values,color=MUTED,  linewidth=1,  zorder=2, label="Buy & Hold", linestyle="--", alpha=0.7)
    ax1.fill_between(eq.index,initial_cap,eq.values,where=(eq.values>=initial_cap),color=AMBER,alpha=0.07)
    ax1.fill_between(eq.index,initial_cap,eq.values,where=(eq.values<initial_cap), color=RED,  alpha=0.12)
    ax1.axhline(initial_cap,color=MUTED,linestyle=":",linewidth=0.6)
    if trades:
        ed=[t.entry_date for t in trades]; xd=[t.exit_date for t in trades if t.exit_date]
        ax1.scatter(ed,[eq.get(d,initial_cap) for d in ed],marker="^",color=GREEN,s=50,zorder=5,label="Entry",linewidths=0)
        ax1.scatter(xd,[eq.get(d,initial_cap) for d in xd],marker="v",color=RED,  s=50,zorder=5,label="Exit", linewidths=0)
    if len(all_results)>1:
        cols2=[GREEN,BLUE,PURPLE,AMBER2]
        for (s2,m2),c2 in zip([(s,r) for s,r in all_results.items() if s!=symbol],cols2):
            eq2=m2.get("equity_curve")
            if eq2 is not None: ax1.plot(eq2.index,eq2.values,color=c2,linewidth=1,alpha=0.7,label=s2.split("/")[0],linestyle="-.")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax1.set_ylabel("Equity",color=MUTED,fontsize=8)
    ax1.legend(loc="upper left",fontsize=7,facecolor=BG3,edgecolor=BORDER,labelcolor=TEXT)
    roll=eq.cummax(); dd=((eq-roll)/roll)*100
    ax2.fill_between(dd.index,0,dd.values,color=RED,alpha=0.6)
    ax2.plot(dd.index,dd.values,color=RED,linewidth=0.7)
    ax2.axhline(0,color=BORDER,linewidth=0.4)
    ax2.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:.0f}%"))
    ax2.set_ylabel("DD%",color=MUTED,fontsize=8)
    st.pyplot(fig,use_container_width=True); plt.close()

    # ── Fear & Greed overlay ──────────────────────────────────────────────
    if show_fg:
        try:
            from core.data_fetcher import fetch_fear_greed
            fg = fetch_fear_greed()
            if not fg.empty:
                st.markdown(f'<div class="sec">FEAR & GREED SENTIMENT OVERLAY</div>',unsafe_allow_html=True)
                fig_fg,ax_fg=dfig(13,2)
                fg_aligned = fg["value"].reindex(eq.index, method="ffill").dropna()
                ax_fg.fill_between(fg_aligned.index, fg_aligned.values,
                                   where=(fg_aligned>=50), color=GREEN, alpha=0.3, label="Greed")
                ax_fg.fill_between(fg_aligned.index, fg_aligned.values,
                                   where=(fg_aligned<50),  color=RED,   alpha=0.3, label="Fear")
                ax_fg.plot(fg_aligned.index, fg_aligned.values, color=AMBER, linewidth=1)
                ax_fg.axhline(50,color=MUTED,linestyle="--",linewidth=0.6)
                ax_fg.set_ylim(0,100); ax_fg.set_ylabel("F&G Index",color=MUTED,fontsize=8)
                ax_fg.legend(fontsize=7,facecolor=BG3,edgecolor=BORDER,labelcolor=TEXT)
                st.pyplot(fig_fg,use_container_width=True); plt.close()
        except Exception as e:
            st.caption(f"Fear & Greed unavailable: {e}")

    # ── Rolling Sharpe ────────────────────────────────────────────────────
    if roll_sh is not None and len(roll_sh) > 10:
        st.markdown(f'<div class="sec">ROLLING 12-MONTH SHARPE</div>',unsafe_allow_html=True)
        fig_rs,ax_rs=dfig(13,2)
        ax_rs.plot(roll_sh.index, roll_sh.values, color=BLUE, linewidth=1.2)
        ax_rs.fill_between(roll_sh.index, 0, roll_sh.values,
                            where=(roll_sh.values>=0), color=GREEN, alpha=0.1)
        ax_rs.fill_between(roll_sh.index, 0, roll_sh.values,
                            where=(roll_sh.values<0),  color=RED,   alpha=0.15)
        ax_rs.axhline(0, color=MUTED, linestyle="--", linewidth=0.6)
        ax_rs.axhline(1, color=GREEN, linestyle=":",  linewidth=0.6, alpha=0.5)
        ax_rs.set_ylabel("Sharpe",color=MUTED,fontsize=8)
        ax_rs.set_title("Rolling Sharpe — is performance consistent over time?",color=TEXT,fontsize=9)
        st.pyplot(fig_rs,use_container_width=True); plt.close()

    # ── Multi-asset comparison table ──────────────────────────────────────
    if len(all_results)>1:
        st.markdown(f'<div class="sec">MULTI-ASSET COMPARISON</div>',unsafe_allow_html=True)
        rows=[]
        for s2,m2 in all_results.items():
            rows.append({"Asset":s2,"Final $":f"${m2.get('final_equity',0):,.0f}",
                         "CAGR%":f"{m2.get('cagr',0):+.1f}","Sharpe":f"{m2.get('sharpe',0):.3f}",
                         "Sortino":f"{m2.get('sortino',0):.3f}","MaxDD%":f"{m2.get('max_drawdown',0):.1f}",
                         "Alpha%":f"{m2.get('alpha',0):+.1f}","PSR%":f"{m2.get('psr',0):.0f}",
                         "Trades":m2.get('total_trades',0),"WinRate%":f"{m2.get('win_rate',0):.1f}"})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)

    # ── Trade log ─────────────────────────────────────────────────────────
    st.markdown(f'<div class="sec">TRADE LOG — {len(trades)} TRADES</div>',unsafe_allow_html=True)
    if trades:
        tdf=pd.DataFrame([{"Entry":str(t.entry_date)[:10],"Exit":str(t.exit_date)[:10] if t.exit_date else "OPEN",
                            "Entry $":round(t.entry_price,2),"Exit $":round(t.exit_price,2) if t.exit_price else None,
                            "PnL%":round(t.pnl_pct*100,2),"PnL$":round(t.pnl,2),
                            "Hold":f"{t.hold_days}d","Reason":t.exit_reason,
                            "Result":"WIN" if t.pnl>0 else "LOSS"} for t in trades])
        st.dataframe(tdf,use_container_width=True,hide_index=True,height=250)
        buf=io.StringIO(); tdf.to_csv(buf,index=False)
        c1e,c2e=st.columns([1,3])
        with c1e: st.download_button("⬇ Trades CSV",buf.getvalue(),f"trades_{symbol.replace('/','_')}.csv","text/csv")
        # Metrics export
        safe_m={k:v for k,v in metrics.items() if not isinstance(v,pd.Series)}
        buf2=io.StringIO(); pd.DataFrame([safe_m]).to_csv(buf2,index=False)
        with c2e: st.download_button("⬇ Metrics CSV",buf2.getvalue(),f"metrics_{symbol.replace('/','_')}.csv","text/csv")
    else:
        st.info("No completed trades for this configuration.")

    # ── AI Agents ─────────────────────────────────────────────────────────
    st.markdown(f'<div class="sec">AI AGENT ANALYSIS</div>',unsafe_allow_html=True)
    ac1,ac2=st.columns(2)
    with ac1:
        st.markdown(f'<div style="font-family:IBM Plex Mono,monospace;font-size:0.62rem;color:{AMBER};letter-spacing:2px;margin-bottom:6px;">AGENT 3 · EVALUATOR + PSR ANALYSIS</div>',unsafe_allow_html=True)
        with st.spinner("Evaluating …"): ev=agent_evaluator(metrics,symbol,method)
        st.markdown(f'<div class="agent-box">{ev}</div>',unsafe_allow_html=True)
    with ac2:
        st.markdown(f'<div style="font-family:IBM Plex Mono,monospace;font-size:0.62rem;color:{AMBER};letter-spacing:2px;margin-bottom:6px;">AGENT 1 · STRATEGY GENERATOR</div>',unsafe_allow_html=True)
        with st.spinner("Generating ideas …"): sg=agent_strategy_generator(metrics,symbol)
        st.markdown(f'<div class="agent-box">{sg}</div>',unsafe_allow_html=True)

    store_strategy(f"{strategy.upper()} {method} {entry_thresh}/{exit_thresh} SL:{sl_pct} on {symbol}",metrics)
    lb_save({"strategy":f"{strategy.upper()} E{entry_thresh}/X{exit_thresh}",
             "symbol":symbol,"sharpe":metrics["sharpe"],"sortino":metrics.get("sortino",0),
             "cagr":metrics["cagr"],"max_dd":metrics["max_drawdown"],
             "alpha":metrics.get("alpha",0),"psr":metrics.get("psr",50),
             "final_eq":metrics["final_equity"],"trades":metrics["total_trades"],
             "sl":str(sl_pct),"tp":str(tp_pct),"regime":regime_method,
             "timestamp":datetime.datetime.utcnow().isoformat()[:16]})

    with st.expander("📚 Strategy Memory"):
        sim=retrieve_similar_strategies(symbol,k=10)
        if sim:
            st.dataframe(pd.DataFrame([{"Strategy":s["strategy"],
                "Sharpe":s["metrics"].get("sharpe"),"CAGR%":s["metrics"].get("cagr"),
                "PSR%":s["metrics"].get("psr"),"MaxDD%":s["metrics"].get("max_drawdown")}
                for s in sim]),use_container_width=True,hide_index=True)

# ══ WALK-FORWARD TAB ═══════════════════════════════════════════════════════
with t_wf:
    st.markdown(f'<div class="sec">WALK-FORWARD VALIDATION — ANTI-OVERFITTING TEST</div>',unsafe_allow_html=True)
    st.markdown(f"""<div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:{MUTED};
        border:1px solid {BORDER};padding:12px;border-radius:4px;margin-bottom:16px;">
    Walk-forward splits your data into rolling windows: optimise on TRAIN → validate on TEST (never seen).
    If OOS Sharpe ≈ IS Sharpe: real edge. If OOS collapses: overfitted to history.
    </div>""",unsafe_allow_html=True)

    if not run_btn or not run_wf:
        st.info("Enable 'Walk-Forward Test' in sidebar and click ▶ RUN BACKTEST")
    else:
        with st.spinner("Running walk-forward validation …"):
            from core.walk_forward import walk_forward_test
            from core.data_fetcher import fetch_data as fd
            _df = fd(symbol)
            wf  = walk_forward_test(_df, strategy=strategy,
                                    stop_loss_pct=sl_pct, take_profit_pct=tp_pct,
                                    method=method)

        if "error" in wf:
            st.error(wf["error"])
        else:
            c1w,c2w,c3w,c4w=st.columns(4)
            kpi(c1w,"OOS SHARPE",    f"{wf['oos_sharpe']:.3f}", "pos" if wf["oos_sharpe"]>0 else "neg")
            kpi(c2w,"OOS CAGR%",     f"{wf['oos_cagr']:+.1f}%","pos" if wf["oos_cagr"]>0 else "neg")
            kpi(c3w,"WINDOWS",       str(wf["n_windows"]))
            avg_is = wf["is_vs_oos"]["IS Sharpe"].mean() if "IS Sharpe" in wf["is_vs_oos"].columns else 0
            overfit = (avg_is - wf["oos_sharpe"]) / avg_is * 100 if avg_is else 0
            kpi(c4w,"OVERFIT DECAY%",f"{overfit:.0f}%", "neg" if overfit>30 else "pos")
            st.markdown("<br>",unsafe_allow_html=True)

            # OOS equity curve
            fig_wf,ax_wf=dfig(13,4)
            oos_eq=wf["oos_equity"]
            ax_wf.plot(oos_eq.index,oos_eq.values,color=GREEN,linewidth=1.5,label="OOS Equity")
            ax_wf.axhline(initial_cap,color=MUTED,linestyle="--",linewidth=0.7)
            # shade windows
            for i,seg in enumerate(wf["segments"]):
                c=AMBER if i%2==0 else BLUE
                ax_wf.axvspan(seg["test_start"],seg["test_end"],alpha=0.05,color=c)
            ax_wf.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
            ax_wf.set_title("Out-of-Sample Equity (stitched across all windows)",color=TEXT,fontsize=9)
            ax_wf.legend(fontsize=7,facecolor=BG3,edgecolor=BORDER,labelcolor=TEXT)
            st.pyplot(fig_wf,use_container_width=True); plt.close()

            st.subheader("IS vs OOS Per Window")
            st.dataframe(wf["is_vs_oos"],use_container_width=True,hide_index=True)

# ══ MONTE CARLO TAB ════════════════════════════════════════════════════════
with t_mc:
    st.markdown(f'<div class="sec">MONTE CARLO RISK SIMULATION — 200 PATHS</div>',unsafe_allow_html=True)
    if not run_btn or not run_mc:
        st.info("Enable 'Monte Carlo' in sidebar and click ▶ RUN BACKTEST")
    else:
        with st.spinner("Simulating 200 paths …"):
            from core.data_fetcher import fetch_data as fd
            from core.signals import generate_signals as gs
            from core.backtester import backtest as bt
            _dmc=fd(symbol); _dmc=gs(_dmc,strategy=strategy,entry_threshold=entry_thresh,exit_threshold=exit_thresh,method=method)
            _rmc=bt(_dmc,initial_capital=initial_cap,stop_loss_pct=sl_pct,take_profit_pct=tp_pct)
            paths=monte_carlo(_rmc.returns,cap=initial_cap)
        fv=paths[:,-1]; p5,p25,p50,p75,p95=np.percentile(fv,[5,25,50,75,95])
        c1m,c2m,c3m,c4m,c5m=st.columns(5)
        kpi(c1m,"P5  WORST CASE",  f"${p5:,.0f}", "neg")
        kpi(c2m,"P25",             f"${p25:,.0f}")
        kpi(c3m,"P50 MEDIAN",      f"${p50:,.0f}")
        kpi(c4m,"P75",             f"${p75:,.0f}", "pos")
        kpi(c5m,"PROB OF PROFIT",  f"{(fv>initial_cap).mean()*100:.0f}%", "pos")
        st.markdown("<br>",unsafe_allow_html=True)
        fig_mc,ax_mc=dfig(13,5)
        days=np.arange(paths.shape[1])
        for p in paths: ax_mc.plot(days,p,color=GREEN if p[-1]>initial_cap else RED,alpha=0.04,linewidth=0.5)
        for pct,col,lw,ls,lbl in[(5,RED,1,"--","P5"),(50,AMBER,2,"-","Median"),(95,GREEN,1,"--","P95")]:
            ax_mc.plot(days,np.percentile(paths,pct,axis=0),color=col,linewidth=lw,linestyle=ls,label=lbl)
        ax_mc.fill_between(days,np.percentile(paths,25,axis=0),np.percentile(paths,75,axis=0),color=AMBER,alpha=0.08)
        ax_mc.axhline(initial_cap,color=MUTED,linestyle=":",linewidth=0.7)
        ax_mc.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
        ax_mc.set_xlabel("Days Forward",color=MUTED,fontsize=8)
        ax_mc.legend(facecolor=BG3,edgecolor=BORDER,labelcolor=TEXT,fontsize=8)
        ax_mc.set_title("Monte Carlo — 200 Resampled Equity Paths (IQR band shaded)",color=TEXT,fontsize=9)
        st.pyplot(fig_mc,use_container_width=True); plt.close()

# ══ HEATMAP TAB ════════════════════════════════════════════════════════════
with t_heat:
    st.markdown(f'<div class="sec">PARAMETER OPTIMISATION HEATMAP</div>',unsafe_allow_html=True)
    if not run_heat or not run_btn:
        st.info("Enable 'Heatmap' in sidebar. ~35 backtests, takes ~30s.")
    else:
        er=list(range(60,86,5)); xr=list(range(10,41,5))
        hs=np.full((len(er),len(xr)),np.nan)
        he=np.full_like(hs,np.nan); hd=np.full_like(hs,np.nan)
        prog=st.progress(0); total=len(er)*len(xr); count=0
        for i,ent in enumerate(er):
            for j,ex in enumerate(xr):
                if ent<=ex: count+=1; prog.progress(count/total); continue
                try:
                    m2=agent_backtester(symbol,float(ent),float(ex),method,
                                        strategy=strategy,stop_loss_pct=sl_pct,
                                        take_profit_pct=tp_pct,initial_capital=initial_cap)
                    hs[i][j]=m2["sharpe"]; he[i][j]=m2["final_equity"]; hd[i][j]=m2["max_drawdown"]
                except: pass
                count+=1; prog.progress(count/total)
        il=[f"E>{e}" for e in er]; cl=[f"X<{x}" for x in xr]
        c1h,c2h,c3h=st.columns(3)
        for title,data,cmap,col in[("Sharpe",hs,"RdYlGn",c1h),("Final $",he,"YlOrRd",c2h),("MaxDD%",hd,"RdYlGn_r",c3h)]:
            with col:
                fh,ah=plt.subplots(figsize=(5,5)); fh.patch.set_facecolor(BG); ah.set_facecolor(BG3)
                fmt=".2f" if title=="Sharpe" else (".0f" if title=="Final $" else ".1f")
                sns.heatmap(pd.DataFrame(data,index=il,columns=cl),annot=True,fmt=fmt,
                            cmap=cmap,linewidths=0.5,ax=ah,cbar_kws={"label":title})
                ah.set_title(f"{title} — {symbol}",color=TEXT,fontsize=9)
                ah.tick_params(colors=MUTED,labelsize=7)
                st.pyplot(fh,use_container_width=True); plt.close()
        bi=np.unravel_index(np.nanargmax(hs),hs.shape)
        st.success(f"🏆 Best Sharpe: Entry>{er[bi[0]]} / Exit<{xr[bi[1]]}  →  Sharpe={hs[bi]:.3f}  FinalEq=${he[bi]:,.0f}")

# ══ CORRELATION TAB ════════════════════════════════════════════════════════
with t_corr:
    st.markdown(f'<div class="sec">ASSET CORRELATION ANALYSIS</div>',unsafe_allow_html=True)
    if not run_btn or len(all_results)<2:
        st.info("Run Multi-Asset mode with 2+ assets to see correlation analysis.")
    else:
        returns_dict={}
        for s2,m2 in all_results.items():
            eq2=m2.get("equity_curve",eq)
            returns_dict[s2.split("/")[0]]=eq2.pct_change().fillna(0)
        ret_df=pd.DataFrame(returns_dict).dropna()
        corr=ret_df.corr()

        c1c,c2c=st.columns([1,1])
        with c1c:
            fig_c,ax_c=plt.subplots(figsize=(5,4))
            fig_c.patch.set_facecolor(BG); ax_c.set_facecolor(BG3)
            mask=np.triu(np.ones_like(corr,dtype=bool),k=1)
            sns.heatmap(corr,annot=True,fmt=".2f",cmap="coolwarm",center=0,
                        vmin=-1,vmax=1,ax=ax_c,linewidths=0.5,
                        cbar_kws={"label":"Pearson Correlation"})
            ax_c.set_title("Return Correlation Matrix",color=TEXT,fontsize=9)
            ax_c.tick_params(colors=TEXT,labelsize=8)
            st.pyplot(fig_c,use_container_width=True); plt.close()
        with c2c:
            st.markdown(f'<div style="font-family:IBM Plex Mono,monospace;font-size:0.72rem;color:{TEXT};line-height:2;padding:10px;">'
                        f'<div style="color:{AMBER};margin-bottom:8px;">INTERPRETATION</div>'
                        f'+1.0 = perfectly correlated (move together)<br>'
                        f' 0.0 = uncorrelated (independent)<br>'
                        f'-1.0 = perfectly inverse (hedge)<br><br>'
                        f'<div style="color:{AMBER};margin-bottom:8px;">PORTFOLIO INSIGHT</div>'
                        f'Low correlation between assets = better diversification.<br>'
                        f'BTC/ETH typically 0.7-0.9 — highly correlated.<br>'
                        f'Adding SOL or BNB may reduce portfolio risk.</div>',unsafe_allow_html=True)
        # Rolling correlation
        if len(ret_df.columns)==2:
            cols_list=ret_df.columns.tolist()
            roll_corr=ret_df[cols_list[0]].rolling(90).corr(ret_df[cols_list[1]])
            fig_rc,ax_rc=dfig(13,2)
            ax_rc.plot(roll_corr.index,roll_corr.values,color=BLUE,linewidth=1.2)
            ax_rc.axhline(0,color=MUTED,linestyle="--",linewidth=0.6)
            ax_rc.axhline(0.7,color=RED,  linestyle=":",linewidth=0.5,alpha=0.7)
            ax_rc.set_title(f"Rolling 90-day Correlation: {cols_list[0]} vs {cols_list[1]}",color=TEXT,fontsize=9)
            ax_rc.set_ylabel("Correlation",color=MUTED,fontsize=8)
            st.pyplot(fig_rc,use_container_width=True); plt.close()

# ══ LEADERBOARD TAB ════════════════════════════════════════════════════════
with t_lb:
    st.markdown(f'<div class="sec">STRATEGY LEADERBOARD — ALL-TIME BEST BY SHARPE</div>',unsafe_allow_html=True)
    rows=lb_load()
    if not rows:
        st.info("No strategies yet. Run backtests to populate.")
    else:
        ldf=pd.DataFrame(rows); ldf.index=ldf.index+1; ldf.index.name="Rank"
        cols_show=["symbol","strategy","sharpe","sortino","cagr","max_dd","alpha","psr","final_eq","trades","sl","tp","regime","timestamp"]
        cols_show=[c for c in cols_show if c in ldf.columns]
        rename={
            "symbol":"Asset","strategy":"Strategy","sharpe":"Sharpe",
            "sortino":"Sortino","cagr":"CAGR%","max_dd":"MaxDD%",
            "alpha":"Alpha%","psr":"PSR%","final_eq":"Final$",
            "trades":"Trades","sl":"Stop","tp":"TP","regime":"Regime","timestamp":"Run At"
        }
        st.dataframe(ldf[cols_show].rename(columns=rename),use_container_width=True,height=500)
        buf3=io.StringIO(); ldf.to_csv(buf3)
        st.download_button("⬇ Export Leaderboard",buf3.getvalue(),"cryptomind_leaderboard.csv","text/csv")

# ══ AI CHAT TAB ════════════════════════════════════════════════════════════
with t_chat:
    st.markdown(f'<div class="sec">AI CHAT — ASK ANYTHING ABOUT YOUR STRATEGY</div>',unsafe_allow_html=True)
    if "chat_history" not in st.session_state: st.session_state.chat_history=[]
    if not run_btn:
        st.info("Run a backtest first, then ask questions here.")
    else:
        for msg in st.session_state.chat_history:
            css="chat-u" if msg["role"]=="user" else "chat-a"
            pre="" if msg["role"]=="user" else f'<strong style="color:{AMBER};font-family:IBM Plex Mono,monospace;font-size:0.6rem;">CRYPTOMIND AI</strong><br>'
            st.markdown(f'<div class="{css}">{pre}{msg["content"]}</div>',unsafe_allow_html=True)
        qs=["Is this safe to trade live?","Why is the PSR low?",
            "How does stop-loss change results?","Best regime filter for this strategy?",
            "What would Kelly sizing do here?","Compare Sharpe to buy-and-hold"]
        cols_q=st.columns(3)
        for i,(sc,sq) in enumerate(zip(cols_q*2,qs)):
            with sc:
                if st.button(sq,key=f"q{i}"):
                    ctx={**metrics,"symbol":symbol,"method":method,"strategy":strategy}
                    with st.spinner(): reply=ai_chat(sq,ctx)
                    st.session_state.chat_history+=[{"role":"user","content":sq},{"role":"assistant","content":reply}]
                    st.rerun()
        uq=st.chat_input("Ask anything about your backtest …")
        if uq:
            ctx={**metrics,"symbol":symbol,"method":method,"strategy":strategy}
            with st.spinner(): reply=ai_chat(uq,ctx)
            st.session_state.chat_history+=[{"role":"user","content":uq},{"role":"assistant","content":reply}]
            st.rerun()
        if st.session_state.chat_history and st.button("🗑 Clear"): st.session_state.chat_history=[]; st.rerun()

# ══ PAPER TRADING TAB ══════════════════════════════════════════════════════
with t_paper:
    st.markdown(f'<div class="sec">PAPER TRADING — LIVE SIMULATION, ZERO REAL MONEY</div>',unsafe_allow_html=True)
    st.markdown(f"""<div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:{MUTED};
        border:1px solid {BORDER};padding:12px;border-radius:4px;margin-bottom:16px;">
    Paper trading fetches the CURRENT live price from Binance and simulates your strategy in real time.
    No real orders are placed. State is saved to SQLite so it persists between sessions.
    </div>""",unsafe_allow_html=True)

    pt_col1,pt_col2=st.columns([1,2])
    with pt_col1:
        pt_symbol = st.selectbox("Paper Symbol",["BTC/USDT","ETH/USDT","SOL/USDT"],key="pt_sym")
        pt_capital= st.number_input("Paper Capital ($)",100,10000,1000,key="pt_cap")
        pt_entry  = st.slider("Entry RSI >",55,85,70,key="pt_entry")
        pt_exit   = st.slider("Exit RSI <",10,45,30,key="pt_exit")
        pt_sl     = st.slider("Stop-Loss %",2,20,8,key="pt_sl") / 100
        tick_btn  = st.button("📡 Get Live Tick", use_container_width=True)
        reset_btn = st.button("🗑 Reset Paper Account", use_container_width=True)

    with pt_col2:
        if tick_btn:
            with st.spinner("Fetching live price …"):
                try:
                    from core.paper_trading import PaperTrader
                    pt = PaperTrader(pt_symbol, pt_capital, pt_entry, pt_exit, stop_loss_pct=pt_sl)
                    tick = pt.tick()
                    if "error" in tick:
                        st.error(tick["error"])
                    else:
                        t1,t2,t3,t4=st.columns(4)
                        action_css="pos" if tick["action"]=="buy" else ("neg" if tick["action"] in("sell","stop_loss") else "muted")
                        kpi(t1,"LIVE PRICE",  f"${tick['price']:,.2f}")
                        kpi(t2,"LIVE RSI",    f"{tick['rsi']:.1f}")
                        kpi(t3,"ACTION",      tick["action"].upper(),action_css)
                        kpi(t4,"TOTAL VALUE", f"${tick['total_value']:,.2f}","pos" if tick['total_value']>pt_capital else "neg")
                        st.markdown(f"""<div style="background:{BG3};border:1px solid {BORDER};border-radius:4px;padding:12px;margin-top:12px;font-family:'IBM Plex Mono',monospace;font-size:0.72rem;">
                        Position: {tick['position']:.6f} {pt_symbol.split('/')[0]}<br>
                        Cash equity: ${tick['equity']:,.2f}<br>
                        Unrealised: ${tick['unrealised']:+,.2f}<br>
                        Timestamp: {tick['timestamp'][:19]}
                        </div>""",unsafe_allow_html=True)
                        # Trade history
                        hist = pt.get_trade_history()
                        if not hist.empty:
                            st.markdown(f'<div class="sec">PAPER TRADE HISTORY</div>',unsafe_allow_html=True)
                            st.dataframe(hist,use_container_width=True,hide_index=True,height=200)
                except Exception as e:
                    st.error(f"Live tick failed: {e}\n\nMake sure you have internet access.")

        if reset_btn:
            try:
                from core.paper_trading import PaperTrader
                pt=PaperTrader(pt_symbol,pt_capital)
                pt.reset()
                st.success("Paper account reset.")
            except Exception as e:
                st.error(str(e))