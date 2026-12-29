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
# Basic facts for the listed stocks, used when Yahoo does not return company details
PROFILES = {
    sym: {"longName": n, "sector": sec, "website": web}
    for sym, n, sec, web in [
        ("RELIANCE.NS", "Reliance Industries Limited", "Energy", "https://www.ril.com"),
        ("TCS.NS", "Tata Consultancy Services Limited", "Technology", "https://www.tcs.com"),
        ("INFY.NS", "Infosys Limited", "Technology", "https://www.infosys.com"),
        ("HDFCBANK.NS", "HDFC Bank Limited", "Financial Services", "https://www.hdfcbank.com"),
        ("ICICIBANK.NS", "ICICI Bank Limited", "Financial Services", "https://www.icicibank.com"),
        ("SBIN.NS", "State Bank of India", "Financial Services", "https://sbi.co.in"),
        ("ITC.NS", "ITC Limited", "Consumer Defensive", "https://www.itcportal.com"),
        ("AAPL", "Apple Inc.", "Technology", "https://www.apple.com"),
        ("MSFT", "Microsoft Corporation", "Technology", "https://www.microsoft.com"),
    ]
}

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

    # Put the live price into today's row so cards, chart and table always agree
    if updated is not None and not pd.isna(live) and updated.date() == data.index[-1].date():
        last = data.index[-1]
        data.loc[last, "Close"] = live
        data.loc[last, "High"] = max(data.loc[last, "High"], live)
        data.loc[last, "Low"] = min(data.loc[last, "Low"], live)
        data = calc_tech_feats(data)

view = data[data.index >= data.index.max() - pd.DateOffset(months=RANGES[period])]
year = data[data.index >= data.index.max() - pd.DateOffset(years=1)]
price = data["Close"].iloc[-1]
change = (price / data["Close"].iloc[-2] - 1) * 100 if len(data) > 1 else 0

st.subheader(f"{symbol}" + ("" if currency == "INR" else f"  ({currency} → INR)"))
cards = st.columns(4)
cards[0].metric("Price", f"₹{price:,.2f}", f"{change:+.2f}%", border=True)
cards[0].caption(f"As of {data.index[-1]:%d %b %Y}")
cards[1].metric(f"{period} return", f"{(view['Close'].iloc[-1] / view['Close'].iloc[0] - 1) * 100:+.2f}%", border=True)
cards[2].metric("52-week high", f"₹{year['High'].max():,.2f}", border=True)
cards[3].metric("52-week low", f"₹{year['Low'].min():,.2f}", border=True)

signal = get_buy_sell_signal(data)

show = {"BUY": st.success, "SELL": st.error}.get(signal, st.warning)
show(f"Educational trend signal: {signal}")
with st.expander("Why this signal?"):
    last, prev = data.iloc[-1], data.iloc[-2]
    st.write(f"- Price is {'above' if last['Close'] > last['SMA_20'] else 'below'} its 20-day average (₹{last['SMA_20']:,.2f}).")
    st.write(f"- The 10-day EMA is {'rising' if last['EMA_10'] > prev['EMA_10'] else 'falling'}.")
    st.write("BUY needs a price above the average and a rising EMA; SELL needs the opposite; "
             "anything else is HOLD. RSI and MACD are on the chart but do not affect this signal.")
st.caption("Calculated from historical closing prices. It is a rule, not a prediction or advice.")

st.caption(f"Price data: Yahoo Finance · loaded {pd.Timestamp.now(tz='Asia/Kolkata'):%d %b %Y, %H:%M} IST")

chart_tab, forecast_tab, news_tab, compare_tab, info_tab = st.tabs(
    ["📊 Chart", "🤖 Forecast", "📰 News", "⚖️ Compare", "🏢 Company & Data"])

with chart_tab:
    st.plotly_chart(create_advanced_chart(view, symbol), use_container_width=True)

with forecast_tab:
    result = get_ml_prediction(data)
    if result is None:
        st.info("Not enough data for a forecast")
    else:
        st.write(f"**Forecast horizon:** the next trading day after {data.index[-1]:%d %b %Y}")
        last_close = data["Close"].iloc[-1]
        actual = result["tests"]["Actual"]
        for col, (model, pred) in zip(st.columns(3), result["models"].items()):
            diff = pred - last_close
            col.metric(f"{model} (predicted)", f"₹{pred:,.2f}", f"{diff:+,.2f} ₹ ({diff / last_close:+.2%})",
                       border=True)
            low, high = (actual / result["tests"][model] - 1).quantile([0.1, 0.9])
            col.caption(f"Typical error range: ₹{pred * (1 + low):,.2f} to ₹{pred * (1 + high):,.2f}")
        st.caption("The range covers the middle 80% of past test errors. It is not a statistical confidence interval.")
        st.write("**Performance on unseen data** (lower is better, errors in ₹)")
        st.dataframe(pd.DataFrame(result["metrics"]).T.round(2), use_container_width=True)
        mae = {m: v["CV MAE"] for m, v in result["metrics"].items()}
        best = min(mae, key=mae.get)
        if best == "Naive baseline":
            st.warning("In cross-validation no model beats the naive baseline, so there is no reliable forecasting edge.")
        else:
            st.info(f"{best} has the lowest cross-validation error; check how large its lead over the baseline is.")
        errors = pd.DataFrame(result["tests"]).drop(columns="Actual").rsub(result["tests"]["Actual"], axis=0)
        st.plotly_chart(px.histogram(errors, barmode="overlay", title="Forecast errors (actual minus predicted)",
                                     labels={"value": "Error in ₹", "variable": "Model"}), use_container_width=True)
        st.plotly_chart(px.line(pd.DataFrame(result["tests"]), title="Actual vs predicted next-day price",
                                labels={"value": "₹", "index": "Forecast date", "variable": ""}),
                        use_container_width=True)
        moves = data["Close"].pct_change().reindex(result["tests"]["Actual"].index).dropna()
        if not moves.empty:
            day = moves.abs().idxmax()
            st.caption(f"Largest one-day price move in the test period: {moves[day]:+.1%} on {day:%d %b %Y}.")
        st.caption("CV MAE is the average over 5 time-ordered folds. Other errors: models train on the older 80% and are tested on the newest 20%. "
                   "A model is only useful if it beats the naive baseline (tomorrow = today).")

with news_tab:
    try:
        news = get_news_sentiment(symbol)
    except Exception:
        news = []
    if news:
        scores = [n["polarity"] for n in news]
        dates = pd.to_datetime([n["date"] for n in news if n["date"]])
        stats = st.columns(4)
        stats[0].metric("Articles analysed", len(news))
        stats[1].metric("Positive", f"{sum(p > 0.05 for p in scores) / len(news):.0%}")
        stats[2].metric("Negative", f"{sum(p < -0.05 for p in scores) / len(news):.0%}")
        stats[3].metric("Neutral", f"{sum(-0.05 <= p <= 0.05 for p in scores) / len(news):.0%}")
        counts = [sum(p > 0.05 for p in scores), sum(p < -0.05 for p in scores)]
        counts.append(len(scores) - sum(counts))
        labels = ["Positive", "Negative", "Neutral"]
        st.plotly_chart(px.pie(names=labels, values=counts, color=labels, title="Sentiment distribution",
                               color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"}),
                        use_container_width=True)
        st.caption("Sentiment is shown for information only. It does not change the forecasts or the trend signal.")
        if len(dates):
            st.caption(f"Latest article: {dates.max():%d %b %Y}")
        st.metric("Average headline polarity (-1 to +1)", f"{sum(n['polarity'] for n in news) / len(news):+.2f}")
        for n in news[:10]:
            p = n["polarity"]
            icon = "🟢" if p > 0.05 else "🔴" if p < -0.05 else "⚪"
            title = f"[{n['title']}]({n['link']})" if n["link"] else n["title"]
            st.markdown(f"{icon} {title} ({p:+.2f})")
            st.caption(" · ".join(x for x in (n["source"], n["date"]) if x))
    else:
        st.info("No recent headlines available")

with compare_tab:
    picks = st.multiselect("Compare with", [s for s in STOCKS.values() if s != symbol])
    series = {}
    for s in [symbol] + picks:
        hist = fetch_stock_data(s, "2y")
        cur = get_currency(s)
        if cur != "INR":
            hist = inr_convert_df(hist, cur)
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
            rows = {}
            for s, c in series.items():
                c = c.dropna()
                recent = c[c.index >= c.index.max() - pd.DateOffset(years=1)]
                ret = {m: (c.iloc[-1] / c[c.index >= c.index.max() - pd.DateOffset(months=m)].iloc[0] - 1) * 100
                       for m in (1, 3)}
                rows[s] = {"1M return %": ret[1], "3M return %": ret[3],
                           "Volatility % (1Y)": recent.pct_change().std() * 252 ** 0.5 * 100,
                           "Max drawdown % (1Y)": (recent / recent.cummax() - 1).min() * 100}
            summary = pd.DataFrame(rows).T
            summary[f"3M vs {symbol} (points)"] = summary["3M return %"] - summary["3M return %"].get(symbol, float("nan"))
            st.dataframe(summary.round(2), use_container_width=True)
            st.caption("All returns are in INR, so foreign stocks include exchange-rate movement.")

with info_tab:
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:
        info = {}
    info = {**PROFILES.get(symbol, {}), **{k: v for k, v in info.items() if v not in (None, "")}}
    st.caption("Company details: Yahoo Finance, with built-in basics as a fallback.")
    fields = [("Company", "longName"), ("Sector", "sector"), ("Industry", "industry"),
              ("P/E ratio", "trailingPE"), ("Beta", "beta"), ("Website", "website")]
    for label, key in fields:
        value = info.get(key, "Not available")
        st.write(f"**{label}:** {f'{value:.2f}' if isinstance(value, float) else value}")
    if any(key not in info for _, key in fields):
        st.info("Some company details could not be retrieved from Yahoo Finance. Try Refresh Data later.")
    volatility = year["Close"].pct_change().std() * 252 ** 0.5 * 100
    st.write(f"**Annualised volatility (1 year):** {volatility:.1f}%")
    table = view[["Open", "High", "Low", "Close", "Volume"]].sort_index(ascending=False)
    table.index = table.index.strftime("%Y-%m-%d")
    st.dataframe(table.round(2), use_container_width=True)
    st.download_button("📥 Download CSV", table.to_csv(), f"{symbol}_data.csv", "text/csv")