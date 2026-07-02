import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def naive_forecast(series):
    y_true = series[1:]
    y_pred = series[:-1]

    return y_true, y_pred


def evaluate_naive(series):
    y_true, y_pred = naive_forecast(series)

    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred))
    }

    return y_true, y_pred, metrics