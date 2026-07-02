import os
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from src.preprocessing import load_power_data
from src.features import make_catboost_features


DATA_PATH = "data/household_power_consumption.txt"
RESULTS_DIR = "results"

RANDOM_STATE = 42
WINDOW_SIZE = 24


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
    }


def stability_drop(clean_value, corrupted_value):
    return ((corrupted_value - clean_value) / clean_value) * 100


def add_noise(series, noise_level=0.05, random_state=42):
    rng = np.random.default_rng(random_state)
    noise = rng.normal(
        loc=0,
        scale=noise_level * np.std(series),
        size=len(series),
    )
    return series + noise


def add_missing_values(series, missing_rate=0.10, random_state=42):
    rng = np.random.default_rng(random_state)

    corrupted = series.copy()
    n_missing = int(len(corrupted) * missing_rate)

    indices = rng.choice(len(corrupted), size=n_missing, replace=False)
    corrupted.iloc[indices] = np.nan

    corrupted = corrupted.interpolate()
    corrupted = corrupted.bfill()
    corrupted = corrupted.ffill()

    return corrupted


def add_spikes(series, spike_rate=0.01, spike_scale=3, random_state=42):
    rng = np.random.default_rng(random_state)

    corrupted = series.copy()
    n_spikes = int(len(corrupted) * spike_rate)

    indices = rng.choice(len(corrupted), size=n_spikes, replace=False)
    corrupted.iloc[indices] += spike_scale * np.std(series)

    return corrupted


def corrupt_test_part(test_series, scenario):
    if scenario == "clean":
        return test_series.copy()

    if scenario == "noise":
        return add_noise(test_series.copy(), noise_level=0.05, random_state=RANDOM_STATE)

    if scenario == "missing":
        return add_missing_values(test_series.copy(), missing_rate=0.10, random_state=RANDOM_STATE)

    if scenario == "spikes":
        return add_spikes(test_series.copy(), spike_rate=0.01, spike_scale=3, random_state=RANDOM_STATE)

    raise ValueError(f"Unknown scenario: {scenario}")


def evaluate_naive(df, val_end_raw, scenario):
    clean_test = df["Global_active_power"].iloc[val_end_raw:].copy()
    corrupted_test = corrupt_test_part(clean_test.copy(), scenario)

    y_true = clean_test.values[1:]
    y_pred = corrupted_test.values[:-1]

    return y_true, y_pred, calculate_metrics(y_true, y_pred)


def train_catboost_clean(df):
    cb_data = make_catboost_features(df)

    X = cb_data.drop(columns=["target", "Global_active_power"])
    y = cb_data["target"]

    n = len(cb_data)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]

    X_val = X.iloc[train_end:val_end]
    y_val = y.iloc[train_end:val_end]

    test_index = cb_data.index[val_end:]

    model = CatBoostRegressor(
        iterations=500,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=RANDOM_STATE,
        verbose=100,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    return model, cb_data, test_index


def evaluate_catboost(model, clean_df, clean_cb_data, test_index, scenario):
    scenario_df = clean_df.copy()

    test_start_time = test_index[0]
    test_start_pos = scenario_df.index.get_loc(test_start_time)

    clean_test_part = scenario_df["Global_active_power"].iloc[test_start_pos:].copy()
    corrupted_test_part = corrupt_test_part(clean_test_part.copy(), scenario)

    scenario_df.loc[corrupted_test_part.index, "Global_active_power"] = corrupted_test_part.values

    scenario_cb_data = make_catboost_features(scenario_df)

    X_test = scenario_cb_data.loc[test_index].drop(columns=["target", "Global_active_power"])

    # Важно: target берем из clean data, а не из corrupted data.
    y_true = clean_cb_data.loc[test_index, "target"].values

    y_pred = model.predict(X_test)

    return y_true, y_pred, calculate_metrics(y_true, y_pred)


def make_lstm_dataset(values, window_size=24):
    X, y, target_positions = [], [], []

    for i in range(window_size, len(values)):
        X.append(values[i - window_size:i])
        y.append(values[i])
        target_positions.append(i)

    return np.array(X), np.array(y), np.array(target_positions)


def train_lstm_clean(df, window_size=24, epochs=15):
    values = df["Global_active_power"].values.astype("float32").reshape(-1, 1)

    n = len(values)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    scaler = MinMaxScaler()
    scaler.fit(values[:train_end])

    values_scaled = scaler.transform(values)

    X_all, y_all, target_positions = make_lstm_dataset(values_scaled, window_size)

    train_mask = target_positions < train_end
    val_mask = (target_positions >= train_end) & (target_positions < val_end)
    test_mask = target_positions >= val_end

    X_train = X_all[train_mask]
    y_train = y_all[train_mask]

    X_val = X_all[val_mask]
    y_val = y_all[val_mask]

    model = Sequential([
        LSTM(64, input_shape=(window_size, 1)),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1),
    ])

    model.compile(
        optimizer="adam",
        loss="mse",
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=64,
        callbacks=[early_stop],
        verbose=1,
    )

    return model, scaler, target_positions, test_mask, val_end


def evaluate_lstm(model, scaler, df, target_positions, test_mask, val_end, scenario, window_size=24):
    clean_values = df["Global_active_power"].values.astype("float32").reshape(-1, 1)

    scenario_values = clean_values.copy()

    clean_test_series = pd.Series(
        clean_values[val_end:, 0],
        index=df.index[val_end:],
    )

    corrupted_test_series = corrupt_test_part(clean_test_series.copy(), scenario)

    scenario_values[val_end:, 0] = corrupted_test_series.values

    scenario_scaled = scaler.transform(scenario_values)

    X_all, _, _ = make_lstm_dataset(scenario_scaled, window_size)
    X_test = X_all[test_mask]

    pred_scaled = model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(pred_scaled).flatten()

    clean_target_positions = target_positions[test_mask]
    y_true = clean_values[clean_target_positions, 0]

    return y_true, y_pred, calculate_metrics(y_true, y_pred)


def save_forecast_plot(y_true, pred_naive, pred_catboost, pred_lstm):
    n_points = 300

    min_len = min(len(y_true), len(pred_naive), len(pred_catboost), len(pred_lstm), n_points)

    plt.figure(figsize=(14, 6))
    plt.plot(y_true[:min_len], label="True", linewidth=2)
    plt.plot(pred_naive[:min_len], label="Naive", alpha=0.8)
    plt.plot(pred_catboost[:min_len], label="CatBoost", alpha=0.8)
    plt.plot(pred_lstm[:min_len], label="LSTM", alpha=0.8)

    plt.title("Forecast comparison on clean test data")
    plt.xlabel("Time step")
    plt.ylabel("Global active power")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{RESULTS_DIR}/forecast_comparison.png", dpi=200)
    plt.close()


def save_metric_plots(clean_metrics_df, robustness_df):
    plt.figure(figsize=(8, 5))
    plt.bar(clean_metrics_df["model"], clean_metrics_df["MAE"])
    plt.title("MAE comparison on clean test data")
    plt.xlabel("Model")
    plt.ylabel("MAE")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/clean_mae_comparison.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(clean_metrics_df["model"], clean_metrics_df["RMSE"])
    plt.title("RMSE comparison on clean test data")
    plt.xlabel("Model")
    plt.ylabel("RMSE")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/clean_rmse_comparison.png", dpi=200)
    plt.close()

    corrupted = robustness_df[robustness_df["scenario"] != "clean"]

    mae_pivot = corrupted.pivot(
        index="scenario",
        columns="model",
        values="MAE_drop_%",
    )[["Naive", "CatBoost", "LSTM"]]

    ax = mae_pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_title("MAE change under corrupted test scenarios")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("MAE change, %")
    ax.axhline(0, linewidth=1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/robustness_mae_drop.png", dpi=200)
    plt.close()

    rmse_pivot = corrupted.pivot(
        index="scenario",
        columns="model",
        values="RMSE_drop_%",
    )[["Naive", "CatBoost", "LSTM"]]

    ax = rmse_pivot.plot(kind="bar", figsize=(10, 6))
    ax.set_title("RMSE change under corrupted test scenarios")
    ax.set_xlabel("Scenario")
    ax.set_ylabel("RMSE change, %")
    ax.axhline(0, linewidth=1)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/robustness_rmse_drop.png", dpi=200)
    plt.close()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    set_seed(RANDOM_STATE)

    print("Loading data...")
    df = load_power_data(DATA_PATH)

    print("Data shape:", df.shape)

    n_raw = len(df)
    val_end_raw = int(n_raw * 0.85)

    scenarios = ["clean", "noise", "missing", "spikes"]
    results = []

    print("\nTraining CatBoost on clean train/val...")
    catboost_model, clean_cb_data, catboost_test_index = train_catboost_clean(df)

    print("\nTraining LSTM on clean train/val...")
    lstm_model, lstm_scaler, target_positions, lstm_test_mask, lstm_val_end = train_lstm_clean(
        df,
        window_size=WINDOW_SIZE,
        epochs=15,
    )

    clean_predictions = {}

    for scenario in scenarios:
        print(f"\nEvaluating scenario: {scenario}")

        y_true_naive, y_pred_naive, naive_metrics = evaluate_naive(
            df,
            val_end_raw=val_end_raw,
            scenario=scenario,
        )

        y_true_cb, y_pred_cb, catboost_metrics = evaluate_catboost(
            catboost_model,
            clean_df=df,
            clean_cb_data=clean_cb_data,
            test_index=catboost_test_index,
            scenario=scenario,
        )

        y_true_lstm, y_pred_lstm, lstm_metrics = evaluate_lstm(
            lstm_model,
            lstm_scaler,
            df,
            target_positions,
            lstm_test_mask,
            lstm_val_end,
            scenario=scenario,
            window_size=WINDOW_SIZE,
        )

        scenario_metrics = {
            "Naive": naive_metrics,
            "CatBoost": catboost_metrics,
            "LSTM": lstm_metrics,
        }

        if scenario == "clean":
            clean_base_metrics = scenario_metrics

            clean_predictions = {
                "y_true": y_true_lstm,
                "Naive": y_pred_naive,
                "CatBoost": y_pred_cb,
                "LSTM": y_pred_lstm,
            }

        for model_name, metrics in scenario_metrics.items():
            clean_metrics = clean_base_metrics[model_name]

            results.append({
                "model": model_name,
                "scenario": scenario,
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "MAE_drop_%": 0.0 if scenario == "clean" else stability_drop(clean_metrics["MAE"], metrics["MAE"]),
                "RMSE_drop_%": 0.0 if scenario == "clean" else stability_drop(clean_metrics["RMSE"], metrics["RMSE"]),
            })

    robustness_df = pd.DataFrame(results)
    robustness_df.to_csv(f"{RESULTS_DIR}/robustness_metrics.csv", index=False)

    clean_metrics_df = robustness_df[robustness_df["scenario"] == "clean"][
        ["model", "MAE", "RMSE"]
    ].copy()

    clean_metrics_df.to_csv(f"{RESULTS_DIR}/clean_metrics.csv", index=False)

    save_forecast_plot(
        y_true=clean_predictions["y_true"],
        pred_naive=clean_predictions["Naive"],
        pred_catboost=clean_predictions["CatBoost"],
        pred_lstm=clean_predictions["LSTM"],
    )

    save_metric_plots(clean_metrics_df, robustness_df)

    print("\nClean metrics:")
    print(clean_metrics_df)

    print("\nRobustness metrics:")
    print(robustness_df)

    print("\nSaved files:")
    print(f"{RESULTS_DIR}/clean_metrics.csv")
    print(f"{RESULTS_DIR}/robustness_metrics.csv")
    print(f"{RESULTS_DIR}/forecast_comparison.png")
    print(f"{RESULTS_DIR}/clean_mae_comparison.png")
    print(f"{RESULTS_DIR}/clean_rmse_comparison.png")
    print(f"{RESULTS_DIR}/robustness_mae_drop.png")
    print(f"{RESULTS_DIR}/robustness_rmse_drop.png")


if __name__ == "__main__":
    main()