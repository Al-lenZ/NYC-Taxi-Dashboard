import streamlit as st
import altair as alt
from pathlib import Path 
import numpy as np 
import pandas as pd 
import geopandas as gpd
from meteostat import Point, Hourly
from datetime import datetime
import json

DATA_DIR = Path('data')
LOOKUPS_DIR = Path('lookups')

sample_type = 'yellow'  # yellow, green
sample_month = "2025-01"  # 2024-01 to 2025-09

def pick_sample(files, name):
    for f in files:
        if f.name == name:
            return f

sample_path = pick_sample(DATA_DIR.glob('*.parquet'), f'{sample_type}_tripdata_{sample_month}.parquet')

def load_all_data(path):
    # Use this with caution! may use a lot memory
    path = Path(path)
    files = sorted(path.glob('*.parquet'))
    dfs = []
    for f in files:
        print(f"Loading {f.name}...")
        df = pd.read_parquet(f)
        dfs.append(df)

    final_df = pd.concat(dfs, ignore_index=True)
    print(f"\nLoaded {len(dfs)} files, total rows: {len(final_df):,}")
    return final_df

def clean_columns(df):
    rename_dict = {
        'tpep_pickup_datetime' : 'pickup_datetime',
        'tpep_dropoff_datetime' : 'dropoff_datetime',
        'lpep_pickup_datetime' : 'pickup_datetime',
        'lpep_dropoff_datetime' : 'dropoff_datetime',
    }
    keep_columns = ['PULocationID', 'DOLocationID', 'pickup_datetime', 'dropoff_datetime',
        'passenger_count', 'trip_distance', 'fare_amount', 'tip_amount', 'total_amount','payment_type',
        'cbd_congestion_fee']
    df = df.rename(columns=rename_dict)
    return df.reindex(columns=keep_columns)

def coerce_timestamps(df):
    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], errors='coerce')
    df['dropoff_datetime'] = pd.to_datetime(df['dropoff_datetime'], errors='coerce')
    return df

def add_duration_and_speed(df):
    df['duration_min'] = (df['dropoff_datetime'] - df['pickup_datetime']).dt.total_seconds() / 60.0
    hours = df['duration_min'] / 60.0
    df['speed_mph'] = np.where(hours > 0, df['trip_distance'] / hours, np.nan)
    return df

def handle_nan(df):
    df = df.dropna(subset=['pickup_datetime', 'dropoff_datetime', 'PULocationID', 'DOLocationID'])
    df['passenger_count'] = df['passenger_count'].fillna(df['passenger_count'].median())
    return df

def clean_payment_type(df):
    payment_map = {
    0: 'Flex Fare trip',
    1: 'Credit card',
    2: 'Cash',
    3: 'No charge',
    4: 'Dispute',
    5: 'Unknown',
    6: 'Voided trip'
}
    df['payment_type'] = df['payment_type'].map(payment_map)
    return df

def basic_clean(df):
    df = df[(df['trip_distance'] > 0) & (df['trip_distance'] < 40)]
    df = df[(df['duration_min'] > 1) & (df['duration_min'] < 120)]
    df = df[(df['speed_mph'] > 0) & (df['speed_mph'] < 80)]
    df = df[(df['passenger_count'] >= 1) & (df['passenger_count'] <= 6)]
    df = df[(df['fare_amount'] > 0) & (df['fare_amount'] < 500)]
    df = df[(df['total_amount'] > 0)]
    df = df[(df['tip_amount'] >= 0)]
    df = df[df['dropoff_datetime'] > df['pickup_datetime']]
    df.fillna({'cbd_congestion_fee': 0, 'airport_fee': 0}, inplace=True)
    df = df.drop_duplicates(subset=['pickup_datetime', 'dropoff_datetime', 'PULocationID', 'DOLocationID'])
    df['weekday'] = df['pickup_datetime'].dt.day_name()
    df['hour'] = df['pickup_datetime'].dt.hour
    # Add is_weekday column: True for Mon-Fri, False for Sat-Sun
    df['is_weekday'] = ~df['weekday'].isin(['Saturday', 'Sunday'])
    return df

def add_weather_data(df):
    """
    Add hourly rainfall data from Meteostat API
    NYC coordinates: 40.7128° N, 74.0060° W
    """
    if 'pickup_datetime' not in df.columns:
        df = df.copy()
        df['rainfall_mm'] = 0.0
        return df

    dt = pd.to_datetime(df['pickup_datetime'], errors='coerce')
    non_null = dt.dropna()

    if non_null.empty:
        df = df.copy()
        df['rainfall_mm'] = 0.0
        return df
    
    # NYC location
    nyc = Point(40.7128, -74.0060)
    
    # Get date range from df
    start = df['pickup_datetime'].min().floor('D')
    end = df['pickup_datetime'].max().ceil('D')

    if pd.isna(start) or pd.isna(end) or end < start:
        df = df.copy()
        df['rainfall_mm'] = 0.0
        return df
    # Fetch hourly weather data
    print(f"Fetching weather data from {start} to {end}...")
    weather = Hourly(nyc, start, end)
    weather = weather.fetch()
    
    # Keep only precipitation (prcp = rainfall in mm)
    weather = weather[['prcp']].reset_index()
    weather.columns = ['datetime_hour', 'rainfall_mm']
    
    # Round pickup time to hour for matching
    df['datetime_hour'] = df['pickup_datetime'].dt.floor('H')
    
    # Merge weather data
    df = df.merge(weather, on='datetime_hour', how='left')
    df['rainfall_mm'] = df['rainfall_mm'].fillna(0)  # Fill missing as no rain
    
    print(f"Weather data merged. {(df['rainfall_mm'] > 0).sum()} trips with rainfall.")
    return df

def month_from_file(path: Path):
    try:
        parts = path.stem.split("_")
        month = parts[-1]
        return pd.to_datetime(month[:7] + "-01", format="%Y-%m-%d", errors="coerce")
    except Exception:
        return None

def list_files():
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
        month = month_from_file(f)
        records.append({"path": f, "taxi_type": taxi_type, "month": month})
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(["month", "taxi_type"])
    return df


def load_data(start_date: pd.Timestamp, end_date: pd.Timestamp):
    """
    everything everywhere all at once
    load dataset, filter by taxi type and month range
    apply cleaning
    Example Usage:
    inds = list_files()
    start = pd.to_datetime(inds["month"]).min().to_timestamp()
    end = pd.to_datetime(inds["month"]).max().to_timestamp()
    df = load_data(start, end)
    """
    file_index = list_files() 

    # Only works for Yellow and Green, no FHV at this point
    wanted = [t.capitalize() for t in ["Yellow","Green"]]

    start_m = pd.Timestamp(start_date).to_period("M")
    end_m   = pd.Timestamp(end_date).to_period("M")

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

        df = clean_columns(df)
        df = coerce_timestamps(df)
        df = add_duration_and_speed(df)
        df = handle_nan(df)
        df = clean_payment_type(df)
        df = basic_clean(df)
        df = add_weather_data(df)

        df["pickup_date"] = df["pickup_datetime"].dt.date
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    data = pd.concat(frames, ignore_index=True)

    d0, d1 = pd.to_datetime(start_date).date(), pd.to_datetime(end_date).date()
    data = data[(data["pickup_date"] >= d0) & (data["pickup_date"] <= d1)].reset_index(drop=True)
    return data

# Streamlit Stuff
st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")
st.header("NYC Taxi Trips Dashboard")
page = st.sidebar.radio(
    "Sections",
    ["Pickup Hour Patterns", "Pickups by Zone"],
)

inds = list_files()
months = pd.to_datetime(inds["month"], errors="coerce")
min_date = months.min().to_period("M").to_timestamp()
max_date = months.max().to_period("M").to_timestamp(how="end")

c1, c2, c3 = st.columns(3)

with c1:
    taxi_choice = st.selectbox(
        "Taxi type",
        ["Yellow", "Green", "Both"],
        index=2,
    )

with c2:
    dr = st.date_input(
        "Timeframe",
        value=(min_date.date(), max_date.date()),
        min_value=min_date.date(),
        max_value = (max_date.date()),
    )
    if isinstance(dr, tuple) and len(dr) == 2:
        start_date, end_date = pd.to_datetime(dr[0]), pd.to_datetime(dr[1])
    else:
        start_date = pd.to_datetime(dr)
        end_date = start_date

with c3:
    rain_min, rain_max = st.slider(
        "Rainfall Amount(mm)",
        min_value=0.0,
        max_value=20.0,
        value=(0.0, 20.0),
        step=0.1
    )

df = load_data(start_date, end_date)


if "rainfall_mm" not in df.columns:
    df["rainfall_mm"] = 0.0

df = df[(df["rainfall_mm"].fillna(0.0) >= rain_min) & (df["rainfall_mm"].fillna(0.0) <= rain_max)]

if page == "Pickup Hour Patterns":
    st.header("Pickup Hourly Counts, Avg Trip Duration Integrated")
    agg = (
        df.groupby("hour", as_index=False)
        .agg(avg_trip_time_min=("duration_min", "mean"),
            pickup_count=("hour", "size"))
        .sort_values("hour")
    )

    chart = (
        alt.Chart(agg)
        .mark_bar()
        .encode(
            x=alt.X("hour:O", title="Pickup Hour", sort="ascending"),
            y=alt.Y("avg_trip_time_min:Q", title="Avg Trip Time (min)"),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("avg_trip_time_min:Q", title="Avg Trip (min)", format=".2f"),
                alt.Tooltip("pickup_count:Q", title="Trip Count", format=","),
            ],
        )
        .properties(height=420)
    )

    # median trip time
    rule = alt.Chart(agg).mark_rule(strokeDash=[4,4]).encode(y="median(avg_trip_time_min):Q")
    st.altair_chart(chart + rule, use_container_width=True)

# section 2: Spatial analysis
if page == "Pickups by Zone":
    st.header("Pickups and Tip Amounts by Zone")

    if df.empty:
        st.info("No trips for the current filters.")
    else:
        @st.cache_data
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

        zones = load_taxi_zones()

        if zones.empty:
            st.error("Could not find a taxi zone boundary file.")
        else:
            agg_zone = (
                df.groupby("PULocationID", as_index=False)
                  .agg(
                      pickup_count=("PULocationID", "size"),
                      mean_tip=("tip_amount", "mean"),
                  )
            )

            map_df = zones.merge(agg_zone, on="PULocationID", how="inner")

            if map_df.empty:
                st.info("No matching zones for current filters.")
            else:
                map_df = map_df.to_crs(epsg=4326) if map_df.crs else map_df
                centroids = map_df.geometry.centroid
                map_df["lon"] = centroids.x
                map_df["lat"] = centroids.y

                # For the following section, plot an ineractive map that shows pickup counts per zone
                # however, does not support legends or color scales by tip amount
                # can switch to the different version below if need, but that one does not have interaction
                # --- begin interactive map
                min_size = 10
                max_size = 800
                min_count = map_df["pickup_count"].min()
                max_count = map_df["pickup_count"].max()

                if max_count > min_count:
                    map_df["size"] = map_df["pickup_count"].apply(
                        lambda x: min_size
                        + (x - min_count) / (max_count - min_count) * (max_size - min_size)
                    )
                else:
                    map_df["size"] = (min_size + max_size) / 2

                st.map(map_df, size="size", use_container_width=True)
                # --- end interactive map

                # --- Non-interactive, but with ave tip amounts map
                # geojson = alt.Data(values=json.loads(map_df.to_json()))

                # tooltip_fields = [
                #     alt.Tooltip("pickup_count:Q", title="Pickup count", format=","),
                #     alt.Tooltip("mean_tip:Q", title="Avg tip ($)", format=".2f"),
                # ]
                # if "zone" in map_df.columns:
                #     tooltip_fields.insert(0, alt.Tooltip("zone:N", title="Zone"))
                # if "borough" in map_df.columns:
                #     tooltip_fields.insert(1, alt.Tooltip("borough:N", title="Borough"))

                # base = (
                #     alt.Chart(geojson)
                #     .mark_geoshape(fill="#f5f5f5", stroke="#cccccc")
                #     .encode()
                #     .project("mercator")
                # )

                # points = (
                #     alt.Chart(map_df)
                #     .mark_circle(opacity=0.8)
                #     .encode(
                #         longitude="lon:Q",
                #         latitude="lat:Q",
                #         size=alt.Size(
                #             "pickup_count:Q",
                #             title="Pickup count",
                #             scale=alt.Scale(type="sqrt", range=[20, 1000]),
                #             legend=alt.Legend(
                #                 title="Pickup count",
                #                 symbolFillColor="#555555",
                #                 symbolStrokeColor="white"),
                #         ),
                #         color=alt.Color(
                #             "mean_tip:Q",
                #             title="Avg tip ($)",
                #             scale=alt.Scale(scheme="viridis"),
                #         ),
                #         tooltip=tooltip_fields,
                #     )
                # )
                # map_chart = (base + points).properties(height=550)
                # st.altair_chart(map_chart, use_container_width=True)