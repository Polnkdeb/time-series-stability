import pandas as pd


def load_power_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=";",
        na_values="?",
        low_memory=False
    )

    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S"
    )

    df["Global_active_power"] = pd.to_numeric(
        df["Global_active_power"],
        errors="coerce"
    )

    df = df[["datetime", "Global_active_power"]]
    df = df.dropna()
    df = df.set_index("datetime")

    hourly = df.resample("1H").mean()
    hourly = hourly.interpolate()

    return hourly