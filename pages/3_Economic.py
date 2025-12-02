import pandas as pd
import streamlit as st

from data_loader import (
    SUPPORTED_TAXI_TYPES,
    available_date_bounds,
    list_data_files,
    load_trip_data,
)

st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")

st.title("Economic Analysis")
st.markdown(
    "Fare, surcharge, and tipping patterns for Yellow/Green taxis (2024-01 to 2025-09)."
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

st.caption(f"Loaded {len(df):,} trips for the selected filters.")

st.markdown(
    """
    TODOs from the proposal:
    - Break down total_amount into fare, surcharges, tips, tolls.
    - Compare distributions (counts and shares) between 2024 and 2025 by zone/time window.
    - Add tip patterns by passenger count and pickup hour with shared filters.
    """
)
