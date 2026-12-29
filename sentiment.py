"""Headline sentiment from Google News RSS, scored with TextBlob."""
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

import streamlit as st
from textblob import TextBlob

FEED = "https://news.google.com/rss/search?q={}&hl=en-IN&gl=IN&ceid=IN:en"


# Names a headline must mention to count as relevant
ALIASES = {
    "RELIANCE": ("Reliance Industries", "RIL"), "TCS": ("TCS", "Tata Consultancy"),
    "INFY": ("Infosys",), "HDFCBANK": ("HDFC Bank",), "ICICIBANK": ("ICICI Bank",),
    "SBIN": ("SBI", "State Bank of India"), "ITC": ("ITC",), "AAPL": ("Apple", "AAPL"),
    "MSFT": ("Microsoft", "MSFT"),
}


# Price-quote pages are not news
QUOTE_PAGE = re.compile(r"(share|stock) price (live|today)|live (share|stock) price|stock quote", re.IGNORECASE)
UP = re.compile(r"\b(rises?|gains?|surges?|jumps?|rall(y|ies)|soars?|beats?|upgrades?|record high|profit (up|growth))\b", re.I)
DOWN = re.compile(r"\b(falls?|drops?|slumps?|plunges?|declines?|sinks?|loses?|misses|downgrades?|probe|record low)\b", re.I)


def score_headline(title):
    """Finance keywords first; TextBlob only when none are present."""
    up, down = len(UP.findall(title)), len(DOWN.findall(title))
    if up or down:
        return (up - down) / (up + down)
    return TextBlob(title).sentiment.polarity


def is_relevant(title, symbol):
    base = symbol.split(".")[0]
    names = ALIASES.get(base, (base,))
    return any(re.search(rf"\b{re.escape(n)}\b", title, re.IGNORECASE) for n in names)


@st.cache_data(ttl=900)
def get_news_sentiment(symbol):
    """Return a list of dicts with title, polarity, source, date and link."""
    base = symbol.split(".")[0]
    query = quote_plus(f'"{ALIASES.get(base, (base,))[0]}" stock when:30d')
    request = Request(FEED.format(query), headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=10) as response:
        root = ET.fromstring(response.read())

    news = []
    for item in root.findall("./channel/item"):
        source = item.findtext("source", "")
        title = item.findtext("title", "").removesuffix(f" - {source}")
        if not title or not is_relevant(title, symbol) or QUOTE_PAGE.search(title):
            continue
        published = item.findtext("pubDate")
        news.append({
            "title": title,
            "polarity": score_headline(title),
            "source": source,
            "date": f"{parsedate_to_datetime(published):%d %b %Y}" if published else "",
            "link": item.findtext("link", ""),
        })
    return news[:30]
