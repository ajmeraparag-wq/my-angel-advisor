import datetime as dt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

try:
    from SmartApi import SmartConnect
    import pyotp
    SMARTAPI_AVAILABLE = True
except ImportError:
    SMARTAPI_AVAILABLE = False

st.set_page_config(
    page_title="360° Wealth & Chart Advisor",
    page_icon="📈",
    layout="centered"
)

st.title("📈 360° Wealth & Chart Advisor")
st.caption("Auto-Updating Angel One Portfolio, Chart Signals & 8–10 Yr Wealth Planner")

# ---------------- Session State Init ----------------
if "holdings_df" not in st.session_state:
    st.session_state["holdings_df"] = pd.DataFrame()
if "last_sync" not in st.session_state:
    st.session_state["last_sync"] = None
if "auto_synced_once" not in st.session_state:
    st.session_state["auto_synced_once"] = False

# ---------------- Helper Functions ----------------
def clean_to_nse_ticker(symbol: str) -> str:
    s = str(symbol).strip().upper()
    if s.endswith("-EQ") or s.endswith("-BE"):
        s = s[:-3]
    if not s.endswith(".NS") and not s.endswith(".BO"):
        s = f"{s}.NS"
    return s

def fetch_angel_one_holdings(api_key: str, client_code: str, pin: str, totp_secret: str):
    if not SMARTAPI_AVAILABLE:
        return pd.DataFrame(), "SmartAPI library install nahi hai."
    try:
        smart_api = SmartConnect(api_key=api_key)
        totp = pyotp.TOTP(totp_secret).now()
        session = smart_api.generateSession(client_code, pin, totp)
        if not session.get("status"):
            return pd.DataFrame(), f"Login failed: {session.get('message')}"

        res = smart_api.allholding()
        data_block = res.get("data", {})
        holdings = data_block.get("holdings", []) if isinstance(data_block, dict) else []
        if not holdings:
            res_alt = smart_api.holding()
            holdings = res_alt.get("data", []) if isinstance(res_alt.get("data"), list) else []

        if not holdings:
            return pd.DataFrame(), "Angel One account me koi holdings nahi mili."

        rows = []
        for h in holdings:
            qty = float(h.get("quantity", 0) or 0) + float(h.get("t1quantity", 0) or 0)
            if qty <= 0:
                continue
            sym = h.get("tradingsymbol", "")
            avg_p = float(h.get("averageprice", 0) or 0)
            rows.append({
                "Symbol": sym,
                "Quantity": qty,
                "Avg_Price": avg_p,
                "NSE_Ticker": clean_to_nse_ticker(sym)
            })
        return pd.DataFrame(rows), "OK"
    except Exception as e:
        return pd.DataFrame(), str(e)

@st.cache_data(ttl=120)
def fetch_price_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    try:
        df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)

        # Technical Indicators
        df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["SMA50"] = df["Close"].rolling(50).mean()
        df["SMA200"] = df["Close"].rolling(200).mean()

        # Bollinger Bands (20, 2)
        bb_mid = df["Close"].rolling(20).mean()
        bb_std = df["Close"].rolling(20).std()
        df["BB_Upper"] = bb_mid + 2 * bb_std
        df["BB_Lower"] = bb_mid - 2 * bb_std

        # RSI 14 (Wilder-style EWM)
        delta = df["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI14"] = 100 - (100 / (1 + rs))

        # MACD (12, 26, 9)
        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

        # 20-Day Avg Volume
        df["Vol20"] = df["Volume"].rolling(20).mean()
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=1800)
def fetch_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        div_rate = info.get("dividendRate")
        trailing_dy = info.get("trailingAnnualDividendYield")

        if div_rate and price and price > 0:
            div_yield = round((div_rate / price) * 100, 2)
        elif trailing_dy:
            div_yield = round(trailing_dy * 100, 2)
        else:
            div_yield = 0.0

        roe = info.get("returnOnEquity")
        roe_pct = round(roe * 100, 2) if roe is not None else None

        de_raw = info.get("debtToEquity")
        de_ratio = round(de_raw / 100, 2) if de_raw is not None else None

        pe = info.get("trailingPE")
        pe = round(pe, 2) if pe is not None else None

        rg = info.get("revenueGrowth")
        rg_pct = round(rg * 100, 2) if rg is not None else None

        payout = info.get("payoutRatio")
        payout_pct = round(payout * 100, 2) if payout is not None else None

        return {
            "Ticker": ticker,
            "Company": info.get("shortName") or ticker,
            "Sector": info.get("sector") or "Unknown",
            "Live_Price": round(float(price), 2) if price else None,
            "Div_Yield": div_yield,
            "Payout_Ratio": payout_pct,
            "ROE": roe_pct,
            "Debt_Eq": de_ratio,
            "PE": pe,
            "Rev_Growth": rg_pct,
            "High_52W": info.get("fiftyTwoWeekHigh"),
            "Low_52W": info.get("fiftyTwoWeekLow"),
        }
    except Exception:
        return {"Ticker": ticker, "Company": ticker, "Sector": "Unknown"}

def analyze_stock_360(ticker: str) -> dict:
    """Fundamentals + Chart Technicals ko combine karke Buy/Hold/Trim/Sell signal aur reasons deta hai."""
    fund = fetch_fundamentals(ticker)
    hist = fetch_price_history(ticker, period="2y")

    if hist.empty:
        fund.update({
            "Tech_Score": 0, "Fund_Score": 0, "Total_Score": 0,
            "Signal": "⚠️ No Chart Data", "Reason": "Price history load nahi hui.",
            "RSI": None, "Support": None, "Resistance": None, "Trend": "Unknown"
        })
        return fund

    last = hist.iloc[-1]
    prev = hist.iloc[-2] if len(hist) > 1 else last
    close = round(float(last["Close"]), 2)
    if not fund.get("Live_Price"):
        fund["Live_Price"] = close

    sma50 = float(last["SMA50"]) if pd.notna(last["SMA50"]) else close
    sma200 = float(last["SMA200"]) if pd.notna(last["SMA200"]) else sma50
    ema20 = float(last["EMA20"]) if pd.notna(last["EMA20"]) else close
    rsi = round(float(last["RSI14"]), 1) if pd.notna(last["RSI14"]) else 50.0
    macd = float(last["MACD"]) if pd.notna(last["MACD"]) else 0.0
    macd_sig = float(last["MACD_Signal"]) if pd.notna(last["MACD_Signal"]) else 0.0
    bb_low = float(last["BB_Lower"]) if pd.notna(last["BB_Lower"]) else close * 0.95
    bb_up = float(last["BB_Upper"]) if pd.notna(last["BB_Upper"]) else close * 1.05

    recent_60 = hist.tail(60)
    support = round(float(min(recent_60["Low"].min(), sma200 if close > sma200 else recent_60["Low"].min())), 2)
    resistance = round(float(recent_60["High"].max()), 2)

    # 1. Fundamental Score (0-50)
    f_score = 0
    sector = str(fund.get("Sector", ""))
    dy = fund.get("Div_Yield") or 0
    roe = fund.get("ROE")
    de = fund.get("Debt_Eq")
    pe = fund.get("PE")
    rg = fund.get("Rev_Growth")

    if dy >= 2.5: f_score += 15
    elif dy >= 1.2: f_score += 10
    elif dy >= 0.4: f_score += 5

    if roe is not None:
        if roe >= 18: f_score += 15
        elif roe >= 13: f_score += 10
        elif roe >= 8: f_score += 4

    if "Financial" in sector:
        f_score += 10
    elif de is not None:
        if de <= 0.35: f_score += 10
        elif de <= 0.8: f_score += 6

    if pe is not None and 5 < pe <= 32: f_score += 5
    if rg is not None and rg >= 8: f_score += 5

    # 2. Technical Chart Score (0-50)
    t_score = 0
    reasons = []

    if close > sma200:
        t_score += 15
        trend = "Bullish (>200 DMA)"
        reasons.append("Long-term Uptrend (200 DMA ke upar)")
    else:
        trend = "Bearish (<200 DMA)"
        reasons.append("Weak Trend (200 DMA ke niche)")

    if close > sma50 and sma50 > sma200:
        t_score += 10
        reasons.append("Golden Structure (50 DMA > 200 DMA)")
    elif close > sma50:
        t_score += 6

    if 35 <= rsi <= 58:
        t_score += 15
        reasons.append(f"Healthy Buy Zone RSI ({rsi})")
    elif 58 < rsi <= 68:
        t_score += 10
        reasons.append(f"Positive Momentum RSI ({rsi})")
    elif rsi < 35:
        t_score += 8
        reasons.append(f"Oversold RSI ({rsi}) - Reversal Watch")
    else:
        t_score += 2
        reasons.append(f"Overbought RSI ({rsi}) - Mehenga Zone")

    if macd > macd_sig:
        t_score += 10
        reasons.append("MACD Bullish Crossover")
    else:
        reasons.append("MACD Weak/Cooling")

    total_score = f_score + t_score

    # 3. Rule-Based Action Signal (Chart + Fundamentals)
    if f_score >= 30 and close > sma200 and 32 <= rsi <= 60:
        signal = "🟢 STRONG BUY / ACCUMULATE"
    elif f_score >= 28 and rsi > 70:
        signal = "🟡 HOLD / OVERBOUGHT (Wait for Dip)"
    elif f_score >= 28 and close <= sma200 and rsi < 40:
        signal = "🟠 VALUE WATCH (Wait for >50 DMA)"
    elif f_score < 20 and close < sma200 and macd < macd_sig:
        signal = "🔴 WEAK / REVIEW SELL"
    elif total_score >= 60:
        signal = "🔵 HOLD & RIDE TREND"
    elif rsi > 74:
        signal = "🟡 PARTIAL PROFIT REVIEW"
    else:
        signal = "⚪ NEUTRAL / HOLD & OBSERVE"

    day_chg = round(((close - float(prev["Close"])) / float(prev["Close"])) * 100, 2) if float(prev["Close"]) > 0 else 0.0

    fund.update({
        "Day_Chg_%": day_chg,
        "EMA20": round(ema20, 2),
        "SMA50": round(sma50, 2),
        "SMA200": round(sma200, 2),
        "BB_Lower": round(bb_low, 2),
        "BB_Upper": round(bb_up, 2),
        "RSI": rsi,
        "MACD": round(macd, 2),
        "MACD_Signal": round(macd_sig, 2),
        "Support": support,
        "Resistance": resistance,
        "Trend": trend,
        "Fund_Score": f_score,
        "Tech_Score": t_score,
        "Total_Score": total_score,
        "Signal": signal,
        "Reason": " | ".join(reasons[:3]),
    })
    return fund

# ---------------- Auto-Sync via Streamlit Secrets ----------------
secrets_available = all(
    k in st.secrets for k in ["ANGEL_API_KEY", "ANGEL_CLIENT_ID", "ANGEL_MPIN", "ANGEL_TOTP_SECRET"]
)

if secrets_available and not st.session_state["auto_synced_once"]:
    df_auto, msg = fetch_angel_one_holdings(
        st.secrets["ANGEL_API_KEY"],
        st.secrets["ANGEL_CLIENT_ID"],
        st.secrets["ANGEL_MPIN"],
        st.secrets["ANGEL_TOTP_SECRET"],
    )
    if not df_auto.empty:
        st.session_state["holdings_df"] = df_auto
        st.session_state["last_sync"] = dt.datetime.now().strftime("%d-%b %I:%M %p")
        st.session_state["auto_synced_once"] = True

# ---------------- Top Controls: Auto-Refresh & Sync ----------------
top_c1, top_c2 = st.columns([2, 1])
refresh_choice = top_c1.selectbox(
    "🔄 Live Auto-Update Mode:",
    ["Manual / On Open", "Every 2 Min", "Every 5 Min", "Every 15 Min"],
    index=1
)
interval_map = {"Manual / On Open": None, "Every 2 Min": 120, "Every 5 Min": 300, "Every 15 Min": 900}
run_every_sec = interval_map[refresh_choice]

if top_c2.button("⚡ Force Sync", use_container_width=True):
    st.cache_data.clear()
    if secrets_available:
        df_auto, msg = fetch_angel_one_holdings(
            st.secrets["ANGEL_API_KEY"],
            st.secrets["ANGEL_CLIENT_ID"],
            st.secrets["ANGEL_MPIN"],
            st.secrets["ANGEL_TOTP_SECRET"],
        )
        if not df_auto.empty:
            st.session_state["holdings_df"] = df_auto
            st.session_state["last_sync"] = dt.datetime.now().strftime("%d-%b %I:%M %p")
    st.rerun()

# Portfolio Connect Box (Collapsed automatically if Secrets auto-synced!)
with st.expander("1️⃣ Angel One Connection Status", expanded=st.session_state["holdings_df"].empty):
    if secrets_available and not st.session_state["holdings_df"].empty:
        st.success(f"✅ Auto-Connected via Secrets! Last Sync: {st.session_state['last_sync']} ({len(st.session_state['holdings_df'])} stocks)")
    else:
        st.info("Tip: Streamlit Secrets me keys daal dene par yeh har baar automatic sync ho jayega.")
        mode = st.radio("Manual Connect:", ["CSV / Excel Upload", "Angel One SmartAPI"], horizontal=True)
        if mode == "CSV / Excel Upload":
            up = st.file_uploader("Upload Angel One Holdings CSV/Excel", type=["csv", "xlsx"])
            if up:
                raw = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
                cmap = {c.lower().strip(): c for c in raw.columns}
                sym_c = next((cmap[k] for k in cmap if "symbol" in k or "stock" in k or "scrip" in k), None)
                qty_c = next((cmap[k] for k in cmap if "qty" in k or "quantity" in k), None)
                avg_c = next((cmap[k] for k in cmap if "avg" in k or "buy" in k or "cost" in k), None)
                if sym_c:
                    temp = pd.DataFrame()
                    temp["Symbol"] = raw[sym_c].dropna().astype(str)
                    temp["Quantity"] = pd.to_numeric(raw[qty_c], errors="coerce").fillna(1) if qty_c else 1
                    temp["Avg_Price"] = pd.to_numeric(raw[avg_c], errors="coerce").fillna(0) if avg_c else 0.0
                    temp["NSE_Ticker"] = temp["Symbol"].apply(clean_to_nse_ticker)
                    st.session_state["holdings_df"] = temp
                    st.session_state["last_sync"] = dt.datetime.now().strftime("%d-%b %I:%M %p")
                    st.success(f"✅ {len(temp)} stocks loaded!")
                else:
                    st.error("Symbol column nahi mila.")
        else:
            k = st.text_input("SmartAPI Key", type="password")
            cid = st.text_input("Client ID")
            mpin = st.text_input("MPIN", type="password")
            totp = st.text_input("TOTP Secret", type="password")
            if st.button("Connect Now", use_container_width=True):
                df_m, msg = fetch_angel_one_holdings(k, cid, mpin, totp)
                if not df_m.empty:
                    st.session_state["holdings_df"] = df_m
                    st.session_state["last_sync"] = dt.datetime.now().strftime("%d-%b %I:%M %p")
                    st.success("✅ Connected & Synced!")
                    st.rerun()
                else:
                    st.error(msg)

# ---------------- Live Auto-Updating Fragment ----------------
@st.fragment(run_every=run_every_sec)
def render_live_dashboard():
    holdings_df = st.session_state["holdings_df"]
    now_str = dt.datetime.now().strftime("%I:%M:%S %p")
    st.caption(f"🟢 Live Engine Active | Last Price Check: {now_str}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🌐 360° Portfolio",
        "📊 Chart & Signals",
        "🎯 New Buys",
        "💰 10-Yr Goal"
    ])

    port_analyzed = pd.DataFrame()

    # ---------- TAB 1: 360° PORTFOLIO ANALYSIS ----------
    with tab1:
        if holdings_df.empty:
            st.warning("Portfolio data load nahi hai. Upar Angel One connect karein (ya Secrets set karein).")
        else:
            rows = []
            for _, r in holdings_df.iterrows():
                a = analyze_stock_360(r["NSE_Ticker"])
                qty = float(r.get("Quantity", 1) or 1)
                avg_p = float(r.get("Avg_Price", 0) or 0)
                live_p = float(a.get("Live_Price") or avg_p or 0)
                if avg_p <= 0:
                    avg_p = live_p

                inv = qty * avg_p
                cur = qty * live_p
                pnl = cur - inv
                pnl_pct = ((cur - inv) / inv * 100) if inv > 0 else 0.0
                est_div = cur * ((a.get("Div_Yield") or 0) / 100)

                a.update({
                    "Qty": qty,
                    "Avg_Buy": round(avg_p, 2),
                    "Invested": round(inv, 2),
                    "Current_Val": round(cur, 2),
                    "PnL_Rs": round(pnl, 2),
                    "PnL_%": round(pnl_pct, 2),
                    "Est_Annual_Div": round(est_div, 2),
                })
                rows.append(a)

            port_analyzed = pd.DataFrame(rows)
            tot_inv = port_analyzed["Invested"].sum()
            tot_cur = port_analyzed["Current_Val"].sum()
            tot_pnl = tot_cur - tot_inv
            tot_pnl_pct = (tot_pnl / tot_inv * 100) if tot_inv > 0 else 0.0
            tot_div = port_analyzed["Est_Annual_Div"].sum()
            port_yield = (tot_div / tot_cur * 100) if tot_cur > 0 else 0.0

            port_analyzed["Weight_%"] = (port_analyzed["Current_Val"] / tot_cur * 100).round(1) if tot_cur > 0 else 0.0

            m1, m2 = st.columns(2)
            m1.metric("Invested Value", f"₹{tot_inv:,.0f}")
            m2.metric("Current Value", f"₹{tot_cur:,.0f}", f"{tot_pnl_pct:+.2f}% (₹{tot_pnl:,.0f})")

            m3, m4 = st.columns(2)
            m3.metric("Est. Annual Dividend", f"₹{tot_div:,.0f}/yr", f"Yield: {port_yield:.2f}%")
            m4.metric("Portfolio Health Score", f"{port_analyzed['Total_Score'].mean():.1f} / 100")

            # --- 360° Observations & Warnings ---
            st.subheader("🧠 360° Portfolio Observations")
            sec_weights = port_analyzed.groupby("Sector")["Weight_%"].sum()
            for sec, w in sec_weights.items():
                if w > 35:
                    st.warning(f"⚠️ **Sector Over-Concentration:** Aapke portfolio ka **{w:.1f}%** hissa sirf **{sec}** me hai. Long-term safety ke liye isse 25–30% se niche laana behtar hai.")

            heavy_stocks = port_analyzed[port_analyzed["Weight_%"] > 20]
            for _, hs in heavy_stocks.iterrows():
                st.warning(f"⚠️ **Single Stock Risk:** **{hs['Company']}** me **{hs['Weight_%']}%** paisa laga hai. Ek stock me 15–20% se zyada exposure risky ho sakta hai.")

            core_sectors = {"Financial Services", "Technology", "Consumer Defensive", "Healthcare", "Energy"}
            owned_sectors = set(port_analyzed["Sector"].unique())
            missing_sectors = core_sectors - owned_sectors
            if missing_sectors:
                st.info(f"🧩 **Missing Defensive/Growth Sectors:** {', '.join(missing_sectors)}. 8–10 saal ke balance ke liye in sectors me quality dividend leaders add karne par vichar karein.")

            weak_traps = port_analyzed[port_analyzed["Signal"].str.contains("WEAK")]
            if not weak_traps.empty:
                st.error(f"🚨 **Review Exit / Caution:** {', '.join(weak_traps['Company'].tolist())} — Fundamentals aur 200-DMA chart dono kamzor hain. Inme bina wajah average-down na karein.")

            accum_list = port_analyzed[port_analyzed["Signal"].str.contains("STRONG BUY")]
            if not accum_list.empty:
                st.success(f"🟢 **Best Existing Stocks to Accumulate:** {', '.join(accum_list['Company'].tolist())} — Strong quality + healthy chart zone me hain.")

            # --- Action Table ---
            st.subheader("📋 Har Stock ka Verdict")
            st.dataframe(
                port_analyzed[["Company", "Weight_%", "PnL_%", "RSI", "Div_Yield", "Signal"]].sort_values(by="Weight_%", ascending=False),
                use_container_width=True,
                hide_index=True
            )

            # --- Sector Donut Chart ---
          
