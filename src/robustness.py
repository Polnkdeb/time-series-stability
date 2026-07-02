import numpy as np
import pandas as pd


def add_noise(series, noise_level=0.05, random_state=42):
    rng = np.random.default_rng(random_state)
    noise = rng.normal(
        loc=0,
        scale=noise_level * np.std(series),
        size=len(series)
    )

    return series + noise


def add_missing_values(series, missing_rate=0.1, random_state=42):
    rng = np.random.default_rng(random_state)

    corrupted = series.copy()
    n_missing = int(len(series) * missing_rate)

    indices = rng.choice(len(series), size=n_missing, replace=False)
    corrupted.iloc[indices] = np.nan

    corrupted = corrupted.interpolate()
    corrupted = corrupted.bfill()
    corrupted = corrupted.ffill()

    return corrupted


def add_spikes(series, spike_rate=0.01, spike_scale=3, random_state=42):
    rng = np.random.default_rng(random_state)

    corrupted = series.copy()
    n_spikes = int(len(series) * spike_rate)

    indices = rng.choice(len(series), size=n_spikes, replace=False)
    corrupted.iloc[indices] += spike_scale * np.std(series)

    return corrupted