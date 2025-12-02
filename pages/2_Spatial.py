import pandas as pd
import streamlit as st

from data_loader import (
    SUPPORTED_TAXI_TYPES,
    available_date_bounds,
    list_data_files,
    load_taxi_zones,
    load_trip_data,
)

st.title("Spatial Analysis")
st.markdown(
    "Pickup intensity by zone for Yellow/Green taxis (2024-01 to 2025-09)."
)

files = list_data_files()
min_date, max_date = available_date_bounds(files)

col1, col2 = st.columns(2)

with col1:
    taxi_choice = st.selectbox(
        "Taxi type",
        (*SUPPORTED_TAXI_TYPES, "Both"),
        index=2,
    )

with col2:
    dr = st.date_input(
        "Timeframe",
        value=(min_date.date(), max_date.date()),
        min_value=min_date.date(),
        max_value=max_date.date(),
    )
    if isinstance(dr, tuple) and len(dr) == 2:
        start_date, end_date = pd.to_datetime(dr[0]), pd.to_datetime(dr[1])
    else:
        start_date = pd.to_datetime(dr)
        end_date = start_date

df = load_trip_data(start_date, end_date, taxi_types=taxi_choice, include_weather=False)

if df.empty:
    st.info("No trips for the current filters.")
else:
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

st.markdown(
    """
    TODOs from the proposal:
    - Add pickup/drop-off choropleths and an origin-destination flow view by zone.
    - Show median duration by origin zone to highlight slow corridors.
    """
)
