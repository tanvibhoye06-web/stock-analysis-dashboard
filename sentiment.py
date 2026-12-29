"""Headline sentiment from Yahoo Finance news, scored with TextBlob."""
import streamlit as st
import yfinance as yf
from textblob import TextBlob


@st.cache_data(ttl=900)
def get_news_sentiment(symbol):
    """Return [(headline, polarity between -1 and 1)]."""
    items = yf.Ticker(symbol).news or []
    titles = [(i.get("content") or i).get("title") for i in items]
    return [(t, TextBlob(t).sentiment.polarity) for t in titles if t]
