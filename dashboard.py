import streamlit as st

from data_loader import available_date_bounds, list_data_files

st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")

st.header("NYC Taxi Trips Dashboard")
st.markdown(
    "Explore NYC TLC Yellow and Green taxi trips from 2024-01 through 2025-09. "
    "We read monthly TLC Parquet files, clean trips (pickup/dropoff times, distance, fare/tip/total, passenger count), "
    "and add hourly rainfall plus taxi zone boundaries for mapping."
)
st.markdown(
    "Jump into the sidebar pages to see when rides happen (Temporal), where they start and end (Spatial), "
    "how fares and tips break down (Economic), and try simple forecasts (Prediction)."
)

preview = list_data_files()
min_date, max_date = available_date_bounds(preview)

if preview.empty:
    st.error("No Parquet trip files found in the data directory.")
else:
    st.markdown("Available monthly files:")
    preview["path"] = preview["path"].astype(str)
    preview = preview.rename(
        columns={
            "taxi_type": "Taxi type",
            "month": "Month",
            "path": "File",
        }
    )
    st.dataframe(preview, hide_index=True, use_container_width=True)
    st.markdown(f"Available date range: **{min_date.date()}** to **{max_date.date()}**.")
