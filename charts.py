"""Plotly technical-analysis chart."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_advanced_chart(data, symbol):
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f'{symbol} Price Action & Moving Averages', 'Volume', 'MACD', 'RSI'),
        row_heights=[0.5, 0.15, 0.2, 0.15]
    )
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=data.index, open=data['Open'], high=data['High'], low=data['Low'], close=data['Close'],
        name='Price', increasing_line_color='#00ff88', decreasing_line_color='#ff4444'), row=1, col=1)

    # MAs
    colors = ['#ffd60a', '#e040fb']
    mas = [('SMA_20', 'SMA 20'), ('SMA_50', 'SMA 50')]
    for i, (ma_col, ma_name) in enumerate(mas):
        if ma_col in data.columns and not data[ma_col].isna().all():
            fig.add_trace(go.Scatter(x=data.index, y=data[ma_col],
                                     line=dict(color=colors[i], width=1.5), name=ma_name), row=1, col=1)

    # Volume
    volume_colors = ['#00ff88' if data['Close'].iloc[i] >= data['Open'].iloc[i] else '#ff4444' for i in range(len(data))]
    fig.add_trace(go.Bar(x=data.index, y=data['Volume'], marker_color=volume_colors, name='Volume', opacity=0.7), row=2, col=1)

    # MACD
    macd = data['Close'].ewm(span=12).mean() - data['Close'].ewm(span=26).mean()
    macd_signal = macd.ewm(span=9).mean()
    macd_hist = macd - macd_signal
    fig.add_trace(go.Scatter(x=data.index, y=macd, line=dict(color='#00e5ff', width=2), name='MACD'), row=3, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=macd_signal, line=dict(color='#ff9500', width=2), name='Signal'), row=3, col=1)
    histogram_colors = ['#00ff88' if val >= 0 else '#ff4444' for val in macd_hist]
    fig.add_trace(go.Bar(x=data.index, y=macd_hist, marker_color=histogram_colors, name='Histogram', opacity=0.6), row=3, col=1)

    # RSI
    delta = data['Close'].diff()
    # Wilder's smoothing
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    fig.add_trace(go.Scatter(x=data.index, y=rsi, line=dict(color='#af52de', width=2), name='RSI'), row=4, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.7, row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.7, row=4, col=1)
    fig.add_hline(y=50, line_dash="dot", line_color="gray", opacity=0.5, row=4, col=1)

    fig.update_layout(
        title=f'{symbol} - Technical Analysis',
        height=900,
        template='plotly_dark',
        showlegend=True
    )

    for i in range(1, 4):
        fig.update_xaxes(showticklabels=False, row=i, col=1)

    # No range slider, and hide weekends and market holidays
    days = data.index.strftime('%Y-%m-%d')
    holidays = [d for d in pd.bdate_range(days[0], days[-1]).strftime('%Y-%m-%d') if d not in set(days)]
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangebreaks=[dict(bounds=['sat', 'mon']), dict(values=holidays)])

    return fig
