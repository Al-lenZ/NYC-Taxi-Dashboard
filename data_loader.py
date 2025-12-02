from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd

DATA_DIR = Path("data")
LOOKUPS_DIR = Path("lookups")

# Project scope: Yellow/Green taxis from 2024-01 to 2025-09.
MIN_DATE = pd.Timestamp("2024-01-01")
MAX_DATE = pd.Timestamp("2025-09-30")
SUPPORTED_TAXI_TYPES = ("Yellow", "Green")


def _month_from_file(path):
    try:
        parts = path.stem.split("_")
        month = parts[-1]
        return pd.to_datetime(month[:7] + "-01", format="%Y-%m-%d", errors="coerce")
    except Exception:
        return None


def list_data_files():
    files = sorted(DATA_DIR.glob("*.parquet"))
    records = []
    for f in files:
        stem = f.stem
        if stem.startswith("yellow"):
            taxi_type = "Yellow"
        elif stem.startswith("green"):
            taxi_type = "Green"
        else:
            continue
        month = _month_from_file(f)
        records.append({"path": f, "taxi_type": taxi_type, "month": month})

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["month", "taxi_type"])
    return df


def available_date_bounds(file_index=None):
    index = file_index if file_index is not None else list_data_files()
    if index.empty:
        return MIN_DATE, MAX_DATE

    months = pd.to_datetime(index["month"], errors="coerce")
    min_date = months.min().to_period("M").to_timestamp() if not months.isna().all() else MIN_DATE
    max_date = months.max().to_period("M").to_timestamp(how="end") if not months.isna().all() else MAX_DATE

    # Ensure we never exceed the scoped range from the proposal/data snapshot.
    min_date = max(min_date, MIN_DATE)
    max_date = min(max_date, MAX_DATE)
    return min_date, max_date


def _clean_columns(df):
    rename_dict = {
        "tpep_pickup_datetime": "pickup_datetime",
        "tpep_dropoff_datetime": "dropoff_datetime",
        "lpep_pickup_datetime": "pickup_datetime",
        "lpep_dropoff_datetime": "dropoff_datetime",
    }
    keep_columns = [
        "PULocationID",
        "DOLocationID",
        "pickup_datetime",
        "dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "fare_amount",
        "tip_amount",
        "total_amount",
        "payment_type",
    ]
    df = df.rename(columns=rename_dict)
    return df.reindex(columns=keep_columns)


def _coerce_timestamps(df):
    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    df["dropoff_datetime"] = pd.to_datetime(df["dropoff_datetime"], errors="coerce")
    return df


def _add_duration_and_speed(df):
    df["duration_min"] = (df["dropoff_datetime"] - df["pickup_datetime"]).dt.total_seconds() / 60.0
    hours = df["duration_min"] / 60.0
    df["speed_mph"] = np.where(hours > 0, df["trip_distance"] / hours, np.nan)
    return df


def _handle_nan(df):
    df = df.dropna(subset=["pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID"])
    df["passenger_count"] = df["passenger_count"].fillna(df["passenger_count"].median())
    return df


def _clean_payment_type(df):
    payment_map = {
        0: "Flex Fare trip",
        1: "Credit card",
        2: "Cash",
        3: "No charge",
        4: "Dispute",
        5: "Unknown",
        6: "Voided trip",
    }
    df["payment_type"] = df["payment_type"].map(payment_map)
    return df


def _basic_clean(df):
    df = df[(df["trip_distance"] > 0) & (df["trip_distance"] < 40)]
    df = df[(df["duration_min"] > 1) & (df["duration_min"] < 120)]
    df = df[(df["speed_mph"] > 0) & (df["speed_mph"] < 80)]
    df = df[(df["passenger_count"] >= 1) & (df["passenger_count"] <= 6)]
    df = df[(df["fare_amount"] > 0) & (df["fare_amount"] < 500)]
    df = df[(df["total_amount"] > 0)]
    df = df[(df["tip_amount"] >= 0)]
    df = df[df["dropoff_datetime"] > df["pickup_datetime"]]
    df.fillna({"airport_fee": 0}, inplace=True)
    df = df.drop_duplicates(subset=["pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID"])
    df["weekday"] = df["pickup_datetime"].dt.day_name()
    df["hour"] = df["pickup_datetime"].dt.hour
    df["is_weekday"] = ~df["weekday"].isin(["Saturday", "Sunday"])
    return df


def _add_weather_data(df):
    """
    Add hourly rainfall data from Meteostat API (NYC coordinates).
    TODO: cache or pre-download to avoid repeated API calls when we finalize the weather feature.
    """
    try:
        from meteostat import Hourly, Point
    except Exception:
        df = df.copy()
        df["rainfall_mm"] = 0.0
        return df

    if "pickup_datetime" not in df.columns:
        df = df.copy()
        df["rainfall_mm"] = 0.0
        return df

    dt = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    non_null = dt.dropna()

    if non_null.empty:
        df = df.copy()
        df["rainfall_mm"] = 0.0
        return df

    nyc = Point(40.7128, -74.0060)

    start = df["pickup_datetime"].min().floor("D")
    end = df["pickup_datetime"].max().ceil("D")

    if pd.isna(start) or pd.isna(end) or end < start:
        df = df.copy()
        df["rainfall_mm"] = 0.0
        return df

    weather = Hourly(nyc, start, end)
    weather = weather.fetch()

    weather = weather[["prcp"]].reset_index()
    weather.columns = ["datetime_hour", "rainfall_mm"]

    df["datetime_hour"] = df["pickup_datetime"].dt.floor("H")
    df = df.merge(weather, on="datetime_hour", how="left")
    df["rainfall_mm"] = df["rainfall_mm"].fillna(0)
    return df


def load_trip_data(start_date, end_date, taxi_types="Both", include_weather=True):
    """
    Load and clean TLC trip data across the scoped window and taxi types.
    """
    file_index = list_data_files()
    if file_index.empty:
        return pd.DataFrame()

    min_date, max_date = available_date_bounds(file_index)
    start_date = max(pd.Timestamp(start_date), min_date)
    end_date = min(pd.Timestamp(end_date), max_date)

    if isinstance(taxi_types, str):
        if taxi_types.lower() == "both":
            wanted = SUPPORTED_TAXI_TYPES
        else:
            wanted = (taxi_types.capitalize(),)
    else:
        wanted = tuple(t.capitalize() for t in taxi_types)

    start_m = pd.Timestamp(start_date).to_period("M")
    end_m = pd.Timestamp(end_date).to_period("M")

    months = pd.to_datetime(file_index["month"], errors="coerce").dt.to_period("M")

    mask = (
        file_index["taxi_type"].isin(wanted)
        & months.notna()
        & (months >= start_m)
        & (months <= end_m)
    )
    chosen = file_index.loc[mask]
    if chosen.empty:
        return pd.DataFrame()

    frames = []
    for _, row in chosen.iterrows():
        df = pd.read_parquet(row["path"])

        if "taxi_type" not in df.columns:
            df["taxi_type"] = row["taxi_type"]

        df = _clean_columns(df)
        df = _coerce_timestamps(df)
        df = _add_duration_and_speed(df)
        df = _handle_nan(df)
        df = _clean_payment_type(df)
        df = _basic_clean(df)
        if include_weather:
            df = _add_weather_data(df)

        df["pickup_date"] = df["pickup_datetime"].dt.date
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    data = pd.concat(frames, ignore_index=True)

    d0, d1 = pd.to_datetime(start_date).date(), pd.to_datetime(end_date).date()
    data = data[(data["pickup_date"] >= d0) & (data["pickup_date"] <= d1)].reset_index(drop=True)
    return data


def load_taxi_zones():
    folder = LOOKUPS_DIR / "taxi_zones"

    if not folder.exists():
        return gpd.GeoDataFrame()

    shp_files = list(folder.glob("*.shp"))
    if not shp_files:
        return gpd.GeoDataFrame()

    path = shp_files[0]
    zones = gpd.read_file(path)
    if "LocationID" in zones.columns and "PULocationID" not in zones.columns:
        zones = zones.rename(columns={"LocationID": "PULocationID"})

    return zones
