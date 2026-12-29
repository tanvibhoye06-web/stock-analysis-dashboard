"""Market data and INR conversion (Yahoo Finance)."""
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


def fetch_stock_data(symbol, period="1y"):
    try:
        stock = yf.Ticker(symbol)
        data = stock.history(period=period)
        return data
    except Exception:
        return pd.DataFrame()

def fetch_live_price(symbol):
    today = datetime.now().strftime('%Y-%m-%d')
    try:
        intra = yf.Ticker(symbol).history(start=today, interval="1m")
        if not intra.empty:
            last = intra.iloc[-1]
            return last['Close'], intra.index[-1]
    except Exception:
        pass
    try:
        price = yf.Ticker(symbol).fast_info['lastPrice']
        return price, None
    except Exception:
        pass
    try:
        data = yf.Ticker(symbol).history(period="2d")
        price = data["Close"].iloc[-1]
        return price, data.index[-1]
    except Exception:
        return np.nan, None

@st.cache_data(ttl=3600)
def get_currency(symbol):
    """Currency the stock is quoted in (e.g. INR, USD, GBP). Falls back to the ticker suffix."""
    try:
        cur = yf.Ticker(symbol).fast_info["currency"]
        if cur:
            return cur
    except Exception:
        pass
    return "INR" if symbol.endswith((".NS", ".BO")) else "USD"


def _fx_ticker(currency):
    # Yahoo uses INR=X for USD->INR and GBPINR=X, EURINR=X, ... for the rest
    return "INR=X" if currency == "USD" else f"{currency}INR=X"


@st.cache_data(ttl=600)
def get_fx_rate(currency):
    """Latest <currency> -> INR rate. Raises on failure so a failed lookup is never cached."""
    if currency == "INR":
        return 1.0
    hist = yf.Ticker(_fx_ticker(currency)).history(period="5d")["Close"].dropna()
    if hist.empty:
        raise ValueError(f"No FX data for {currency}")
    return float(hist.iloc[-1])


def inr_factor(currency):
    """Multiplier that turns a quoted price into INR (NaN if the rate is unavailable)."""
    scale = 1.0
    if currency == "GBp":          # London quotes in pence
        currency, scale = "GBP", 0.01
    try:
        return get_fx_rate(currency) * scale
    except Exception:
        return np.nan


def inr_convert_df(data, currency="USD"):
    """Convert OHLC columns to INR using the exchange rate of each trading day."""
    if data.empty or 'Close' not in data.columns or currency == "INR":
        return data
    scale = 1.0
    if currency == "GBp":
        currency, scale = "GBP", 0.01
    try:
        start = data.index.min().tz_localize(None).normalize() - pd.Timedelta(days=7)
        end = data.index.max().tz_localize(None).normalize() + pd.Timedelta(days=2)
        fx = yf.Ticker(_fx_ticker(currency)).history(start=start, end=end)["Close"].dropna()
        if fx.empty:
            return pd.DataFrame()  # never show foreign prices as INR
    except Exception:
        return pd.DataFrame()

    fx.index = fx.index.tz_localize(None).normalize()
    data = data.copy()
    data.index = data.index.tz_localize(None).normalize()
    fx = fx[~fx.index.duplicated(keep="last")]
    fx_aligned = fx.reindex(fx.index.union(data.index)).ffill().bfill().reindex(data.index)

    for col in ['Open', 'High', 'Low', 'Close']:
        if col in data.columns:
            data[col] = data[col] * fx_aligned.values * scale
    return data


def fetch_live_price_inr(symbol):
    """Live price converted to INR."""
    price, dt = fetch_live_price(symbol)
    if pd.isna(price):
        return np.nan, dt
    return price * inr_factor(get_currency(symbol)), dt
