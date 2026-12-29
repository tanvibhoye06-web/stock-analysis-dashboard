"""Next-day return forecasting, evaluated chronologically against a naive baseline."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBRegressor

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

    def score(pred):
        err = actual - pred
        real_ret, pred_ret = actual / today - 1, pred / today - 1
        r2 = 1 - ((real_ret - pred_ret) ** 2).sum() / ((real_ret - real_ret.mean()) ** 2).sum()
        moved = pred_ret != 0  # the naive baseline predicts no direction
        hit = (pred_ret[moved] > 0) == (real_ret[moved] > 0)
        return {"R² (returns)": r2, "Direction %": hit.mean() * 100 if moved.any() else float("nan"),
                "MAE": err.abs().mean(), "RMSE": (err ** 2).mean() ** 0.5,
                "MAPE %": (err / actual).abs().mean() * 100}

    # Index is the day each forecast was made; values are for the following day
    tests = {"Actual": actual}
    result = {"models": {}, "metrics": {"Naive baseline": score(today)}}
    folds = list(TimeSeriesSplit(n_splits=5).split(X_hist))  # always train on past, test on later data

    def cv_mae(model=None):
        errors = []
        for train, test in folds:
            base = close.loc[X_hist.index[test]]
            ret = model.fit(X_hist.iloc[train], y_hist.iloc[train]).predict(X_hist.iloc[test]) if model else 0
            errors.append((base * (y_hist.iloc[test] - ret)).abs().mean())
        return sum(errors) / len(errors)

    result["metrics"]["Naive baseline"]["CV MAE"] = cv_mae()
    for name, model in [
        ("Random Forest", RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)),
        ("Linear Regression", LinearRegression()),
        ("XGBoost", XGBRegressor(n_estimators=100, max_depth=2, learning_rate=0.03, random_state=42)),
    ]:
        model.fit(X_hist.iloc[:cut], y_hist.iloc[:cut])
        tests[name] = today * (1 + model.predict(X_hist.iloc[cut:]))
        result["metrics"][name] = score(tests[name])
        result["metrics"][name]["CV MAE"] = cv_mae(model)
        model.fit(X_hist, y_hist)
        result["models"][name] = close.loc[X.index[-1]] * (1 + model.predict(X.tail(1))[0])
    result["tests"] = tests
    return result
