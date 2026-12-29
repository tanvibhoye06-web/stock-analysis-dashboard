"""Technical indicators and the rule-based signal."""


def calc_tech_feats(df):
    df = df.copy()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['EMA_10'] = df['Close'].ewm(span=10).mean()
    df['VOL_20'] = df['Close'].rolling(20).std()
    df['RET_5'] = df['Close'].pct_change(5)
    return df

def get_buy_sell_signal(df):
    if len(df) < 2:
        return "HOLD"
    last = df.iloc[-1]
    prev = df.iloc[-2]
    if last['Close'] > last['SMA_20'] and last['EMA_10'] > prev['EMA_10']:
        return "BUY"
    elif last['Close'] < last['SMA_20'] and last['EMA_10'] < prev['EMA_10']:
        return "SELL"
    return "HOLD"
