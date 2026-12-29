import pandas as pd

from indicators import get_buy_sell_signal


def test_buy_signal():
    df = pd.DataFrame({"Close": [10, 12], "SMA_20": [10, 10], "EMA_10": [10, 11]})
    assert get_buy_sell_signal(df) == "BUY"
