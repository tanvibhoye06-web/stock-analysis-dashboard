"""Next-day return forecasting, evaluated chronologically against a naive baseline."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

from indicators import calc_tech_feats


def get_ml_prediction(df):
    """Return {model: (next_price, test_mae)} plus baseline MAE, or None if data is short."""
    f = calc_tech_feats(df)
    close = f["Close"]
    # Scale-free features: tree models cannot extrapolate raw price levels
    X = f[["SMA_20", "SMA_50", "EMA_10", "VOL_20"]].div(close, axis=0)
    X["RET_5"] = f["RET_5"]
    X = X.dropna()
    y = (close.shift(-1) / close - 1).reindex(X.index)
    known = y.notna()  # the latest day has no "tomorrow" yet
    X_hist, y_hist = X[known], y[known]
    if len(X_hist) < 60:
        return None
    cut = int(len(X_hist) * 0.8)  # no shuffling: train on the past, test on the future
    today = close.loc[X_hist.index[cut:]]
    actual = today * (1 + y_hist.iloc[cut:])
    result = {"baseline_mae": mean_absolute_error(actual, today), "models": {}}
    for name, model in [
        ("Random Forest", RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)),
        ("Linear Regression", LinearRegression()),
    ]:
        model.fit(X_hist.iloc[:cut], y_hist.iloc[:cut])
        mae = mean_absolute_error(actual, today * (1 + model.predict(X_hist.iloc[cut:])))
        model.fit(X_hist, y_hist)
        price = close.loc[X.index[-1]] * (1 + model.predict(X.tail(1))[0])
        result["models"][name] = (price, mae)
    return result
