"""Streamlit UI for the INR Stock Analysis Dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

from charts import create_advanced_chart
from data import fetch_live_price_inr, fetch_stock_data, get_currency, inr_convert_df
from indicators import calc_tech_feats, get_buy_sell_signal
from models import get_ml_prediction
from sentiment import get_news_sentiment

st.set_page_config(page_title="INR Stock Analysis Dashboard", page_icon="📈", layout="wide")

STOCKS = {
    "Reliance Industries": "RELIANCE.NS", "TCS": "TCS.NS", "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS", "SBI": "SBIN.NS",
    "ITC": "ITC.NS", "Apple": "AAPL", "Microsoft": "MSFT",
}
RANGES = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12, "2Y": 24}

st.sidebar.header("Controls")
name = st.sidebar.selectbox("Stock", list(STOCKS))
custom = st.sidebar.text_input("Or type any ticker").upper().strip()
symbol = custom or STOCKS[name]
period = st.sidebar.radio("Time range", list(RANGES), index=3, horizontal=True)
if st.sidebar.button("Refresh Data"):
    st.cache_data.clear()
    st.rerun()
st.sidebar.caption("Educational project. Not financial advice.")

st.title("📈 INR Stock Analysis Dashboard")

with st.spinner("Loading market data..."):
    currency = get_currency(symbol)
    data = fetch_stock_data(symbol, "2y")
    if currency != "INR":
        data = inr_convert_df(data, currency)
    if data.empty:
        st.error(f"No price data for {symbol}. Check the ticker or try again later.")
        st.stop()
    data = calc_tech_feats(data.dropna(subset=["Close"]))
    live, updated = fetch_live_price_inr(symbol)

view = data[data.index >= data.index.max() - pd.DateOffset(months=RANGES[period])]
year = data[data.index >= data.index.max() - pd.DateOffset(years=1)]
price = data["Close"].iloc[-1] if pd.isna(live) else live
change = (price / data["Close"].iloc[-2] - 1) * 100 if len(data) > 1 else 0

st.subheader(f"{symbol}" + ("" if currency == "INR" else f"  ({currency} → INR)"))
cards = st.columns(4)
cards[0].metric("Price", f"₹{price:,.2f}", f"{change:+.2f}%", border=True)
cards[1].metric(f"{period} return", f"{(view['Close'].iloc[-1] / view['Close'].iloc[0] - 1) * 100:+.2f}%", border=True)
cards[2].metric("52-week high", f"₹{year['High'].max():,.2f}", border=True)
cards[3].metric("52-week low", f"₹{year['Low'].min():,.2f}", border=True)

signal = get_buy_sell_signal(data)
show = {"BUY": st.success, "SELL": st.error}.get(signal, st.warning)
show(f"Trend signal: {signal} (based on 20-day average and 10-day EMA)")

chart_tab, forecast_tab, news_tab, compare_tab, info_tab = st.tabs(
    ["📊 Chart", "🤖 Forecast", "📰 News", "⚖️ Compare", "🏢 Company & Data"])

with chart_tab:
    st.plotly_chart(create_advanced_chart(view, symbol), use_container_width=True)

with forecast_tab:
    result = get_ml_prediction(data)
    if result is None:
        st.info("Not enough data for a forecast")
    else:
        for col, (model, (pred, mae)) in zip(st.columns(2), result["models"].items()):
            col.metric(model, f"₹{pred:,.2f}", border=True)
        errors = {m: v[1] for m, v in result["models"].items()}
        errors["Naive baseline"] = result["baseline_mae"]
        fig = px.bar(x=list(errors), y=list(errors.values()), title="Test error in ₹ (lower is better)",
                     labels={"x": "", "y": "Mean absolute error"})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("A model is only useful if its error is lower than the naive baseline (tomorrow = today).")

with news_tab:
    try:
        news = get_news_sentiment(symbol)
    except Exception:
        news = []
    if news:
        st.metric("Average headline polarity (-1 to +1)", f"{sum(p for _, p in news) / len(news):+.2f}")
        for title, p in news[:6]:
            icon = "🟢" if p > 0.05 else "🔴" if p < -0.05 else "⚪"
            st.write(f"{icon} {title} ({p:+.2f})")
    else:
        st.info("No recent headlines available")

with compare_tab:
    picks = st.multiselect("Compare with", [s for s in STOCKS.values() if s != symbol])
    series = {}
    for s in [symbol] + picks:
        hist = fetch_stock_data(s, "2y")
        if hist.empty:
            st.warning(f"No data for {s}")
            continue
        close = hist["Close"].dropna()
        close.index = close.index.tz_localize(None).normalize()
        series[s] = close
    if series:
        table = pd.DataFrame(series).sort_index().ffill()
        table = table[table.index >= table.index.max() - pd.DateOffset(months=RANGES[period])].dropna()
        if not table.empty:
            returns = (table / table.iloc[0] - 1) * 100
            st.plotly_chart(px.line(returns, labels={"value": "Return %", "index": "", "variable": "Stock"}),
                            use_container_width=True)
            st.caption("Percentage change in each stock's own currency.")

with info_tab:
    try:
        info = yf.Ticker(symbol).info
    except Exception:
        info = {}
    for label, key in [("Company", "longName"), ("Sector", "sector"), ("Industry", "industry"),
                       ("P/E ratio", "trailingPE"), ("Beta", "beta"), ("Website", "website")]:
        st.write(f"**{label}:** {info.get(key, 'N/A')}")
    table = view[["Open", "High", "Low", "Close", "Volume"]].sort_index(ascending=False)
    table.index = table.index.strftime("%Y-%m-%d")
    st.dataframe(table.round(2), use_container_width=True)
    st.download_button("📥 Download CSV", table.to_csv(), f"{symbol}_data.csv", "text/csv")