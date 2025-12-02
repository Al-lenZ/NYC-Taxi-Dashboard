import altair as alt
import pandas as pd
import streamlit as st

from data_loader import (
    SUPPORTED_TAXI_TYPES,
    available_date_bounds,
    list_data_files,
    load_trip_data,
)

st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")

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

    st.subheader("Weekly Patterns Heatmap")

    df["weekday"] = df["pickup_datetime"].dt.day_name()
    df["hour"] = df["pickup_datetime"].dt.hour

    heat = (
        df.groupby(["weekday", "hour"], as_index=False)
        .agg(
            pickup_count=("hour", "size"),
            median_duration=("duration_min", "median"),
        )
    )

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    heat["weekday"] = pd.Categorical(heat["weekday"], categories=days, ordered=True)

    heatmap = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("hour:O", title="Hour of Day"),
            y=alt.Y("weekday:O", title="Day of Week"),
            color=alt.Color("pickup_count:Q", title="Trip Count", scale=alt.Scale(scheme="goldred")),
            tooltip=[
                "weekday",
                "hour",
                alt.Tooltip("pickup_count:Q", format=","),
                alt.Tooltip("median_duration:Q", format=".1f", title="Median Min"),
            ],
        )
        .properties(height=350)
    )

    st.altair_chart(heatmap, use_container_width=True)


    st.subheader("2024 vs 2025 Comparison")
    df["year"] = df["pickup_datetime"].dt.year
    df["year_month"] = df["pickup_datetime"].dt.to_period("M")

    comp = (
        df.groupby(["year", "year_month"], as_index=False)
        .agg(n_trips=("pickup_datetime", "size"))
    )

    comp["month_label"] = comp["year_month"].astype(str)

    compare_chart = (
        alt.Chart(comp)
        .mark_line(point=True)
        .encode(
            x=alt.X("month_label:O", title="Month"),
            y=alt.Y("n_trips:Q", title="Trip Count"),
            color=alt.Color("year:N", title="Year"),
            tooltip=[
                alt.Tooltip("year:N", title="Year"),
                alt.Tooltip("month_label:O", title="Month"),
                alt.Tooltip("n_trips:Q", title="Trip Count", format=","),
            ],
        )
        .properties(height=350)
    )

    st.altair_chart(compare_chart, use_container_width=True)
