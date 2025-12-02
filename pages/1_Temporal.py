import altair as alt
import pandas as pd
import streamlit as st

from data_loader import (
    SUPPORTED_TAXI_TYPES,
    available_date_bounds,
    list_data_files,
    load_trip_data,
)

st.title("Temporal Analysis")
st.markdown(
    "Hourly and weekly rhythms for Yellow/Green taxis (2024-01 to 2025-09)."
)

files = list_data_files()
min_date, max_date = available_date_bounds(files)

c1, c2, c3 = st.columns(3)

with c1:
    taxi_choice = st.selectbox(
        "Taxi type",
        (*SUPPORTED_TAXI_TYPES, "Both"),
        index=2,
    )

with c2:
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

with c3:
    rain_min, rain_max = st.slider(
        "Rainfall Amount (mm)",
        min_value=0.0,
        max_value=20.0,
        value=(0.0, 20.0),
        step=0.1,
    )

df = load_trip_data(start_date, end_date, taxi_types=taxi_choice, include_weather=True)

if "rainfall_mm" not in df.columns:
    df["rainfall_mm"] = 0.0

df = df[(df["rainfall_mm"].fillna(0.0) >= rain_min) & (df["rainfall_mm"].fillna(0.0) <= rain_max)]

if df.empty:
    st.info("No trips for the current filters.")
else:
    st.subheader("Pickup Hour Patterns")
    agg = (
        df.groupby("hour", as_index=False)
        .agg(
            avg_trip_time_min=("duration_min", "mean"),
            pickup_count=("hour", "size"),
        )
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
    rule = alt.Chart(agg).mark_rule(strokeDash=[4, 4]).encode(y="median(avg_trip_time_min):Q")
    st.altair_chart(chart + rule, use_container_width=True)

st.markdown(
    """
    TODOs from the proposal:
    - Add time-of-week heatmaps for pickups and median duration.
    - Slice by weather conditions (hourly) without expanding beyond the 2024-01 to 2025-09 window.
    - Compare 2024 vs 2025 patterns with shared filters across tabs.
    """
)
