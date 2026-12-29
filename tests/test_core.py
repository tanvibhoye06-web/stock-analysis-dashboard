import numpy as np
import pandas as pd

from indicators import get_buy_sell_signal
from models import get_ml_prediction
from sentiment import is_relevant, score_headline


def test_buy_signal():
    df = pd.DataFrame({"Close": [10, 12], "SMA_20": [10, 10], "EMA_10": [10, 11]})
    assert get_buy_sell_signal(df) == "BUY"


def test_no_future_leakage():
    close = pd.Series(1000 + np.random.default_rng(0).normal(0, 10, 300).cumsum(),
                      index=pd.date_range("2025-01-01", periods=300, freq="B"))
    changed = close.copy()
    changed.iloc[-10:] *= 1.5  # alter only the "future"
    before = get_ml_prediction(pd.DataFrame({"Close": close}))["tests"]
    after = get_ml_prediction(pd.DataFrame({"Close": changed}))["tests"]
    for name in ("Random Forest", "Linear Regression", "XGBoost"):
        pd.testing.assert_series_equal(before[name].iloc[:-15], after[name].iloc[:-15])


def test_news_filter():
    assert is_relevant("Infosys wins new deal", "INFY.NS")
    assert not is_relevant("Markets close higher", "INFY.NS")


def test_falling_headline_is_negative():
    assert score_headline("Infosys stock falls 10% in a month") < 0
