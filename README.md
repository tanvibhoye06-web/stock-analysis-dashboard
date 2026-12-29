# INR Stock Analysis & ML Dashboard

A Streamlit app that analyses stocks in Indian rupees, with technical analysis, next-day forecasts and news sentiment.

## Features
- Latest price for any ticker, converting foreign stocks to INR
- Candlestick chart with SMA, volume, MACD and RSI
- Rule-based BUY / SELL / HOLD trend signal
- Random Forest, Linear Regression and XGBoost forecasts with time-series cross-validation and compared with a naive baseline
- Headline sentiment scoring with finance keywords and TextBlob
- CSV export

## Tech stack
Python, Streamlit, pandas, scikit-learn, Plotly, yfinance, TextBlob

## Run locally (Python 3.11+)
    python -m venv venv
    venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

## Tests
    pip install pytest
    python -m pytest

## Limitations
Data comes from Yahoo Finance and may be delayed. TextBlob is a general-purpose model, not tuned for financial text. Educational project, not financial advice.
