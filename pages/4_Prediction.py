import pandas as pd
import streamlit as st

from data_loader import (
    SUPPORTED_TAXI_TYPES,
    available_date_bounds,
    list_data_files,
    load_trip_data,
)

st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")

st.title("Prediction")
st.markdown(
    "Baseline models for trip duration and total cost using pickup info only. "
    "Scope: Yellow/Green taxis, 2024-01 to 2025-09"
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
        "Training window",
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
st.caption(f"Loaded {len(df):,} trips for prototyping models.")

st.markdown(
    """
    TODOs from the proposal:
    - Build baseline models (e.g., linear/Poisson regression) for duration and total_amount using pickup features.
    - Experiment with tree-based models for zone/time interactions; include weather where available.
    - Add a simple form for predictions with uncertainty bands, keeping to 2024-01 to 2025-09 data.
    """
)
