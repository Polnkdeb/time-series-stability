import pandas as pd


def make_catboost_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
        data[f"lag_{lag}"] = data["Global_active_power"].shift(lag)

    data["rolling_mean_3"] = data["Global_active_power"].shift(1).rolling(3).mean()
    data["rolling_mean_24"] = data["Global_active_power"].shift(1).rolling(24).mean()
    data["rolling_std_24"] = data["Global_active_power"].shift(1).rolling(24).std()

    data["hour"] = data.index.hour
    data["dayofweek"] = data.index.dayofweek
    data["month"] = data.index.month

    data["target"] = data["Global_active_power"].shift(-1)

    data = data.dropna()
    return data