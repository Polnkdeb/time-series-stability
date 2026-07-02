import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


def make_lstm_dataset(values, window_size=24):
    X, y = [], []

    for i in range(window_size, len(values)):
        X.append(values[i - window_size:i])
        y.append(values[i])

    X = np.array(X)
    y = np.array(y)

    return X, y


def train_lstm(df, window_size=24):
    values = df["Global_active_power"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    values_scaled = scaler.fit_transform(values)

    X, y = make_lstm_dataset(values_scaled, window_size)

    n = len(X)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)

    X_train = X[:train_end]
    y_train = y[:train_end]

    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]

    X_test = X[val_end:]
    y_test = y[val_end:]

    model = Sequential([
        LSTM(64, input_shape=(window_size, 1)),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=15,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1
    )

    y_pred_scaled = model.predict(X_test)

    y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
    y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = {
        "MAE": mean_absolute_error(y_test_real, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test_real, y_pred))
    }

    return model, X_test, y_test_real, y_pred, metrics, scaler