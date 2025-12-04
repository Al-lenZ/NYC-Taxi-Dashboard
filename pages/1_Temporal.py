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

c1, c2 = st.columns(2)

with c1:
    taxi_choice = st.selectbox(
        "Taxi type",
        (*SUPPORTED_TAXI_TYPES, "Both"),
        index=1,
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

df = load_trip_data(start_date, end_date, taxi_types=taxi_choice, include_weather=True)

if "rainfall_mm" not in df.columns:
    df["rainfall_mm"] = 0.0

st.caption(f"Loaded {len(df):,} trips for the selected filters.")

if df.empty:
    st.info("No trips for the current filters.")
else:
    st.subheader("Pickup Hour Patterns")
    st.caption("Bars show mean trip duration by pickup hour for the current filters. Dashed line marks the median duration.")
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

    st.subheader("Weekly Patterns Heatmaps")
    st.caption("Left: trip counts by weekday/hour. Right: median trip duration (minutes).")

    heat = (
        df.groupby(["day_name", "hour"], as_index=False)
        .agg(
            pickup_count=("hour", "size"),
            median_duration=("duration_min", "median"),
        )
    )

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    heatmap_counts = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("hour:O", title="Hour of Day"),
            y=alt.Y("day_name:O", title="Day of Week", sort=days),
            color=alt.Color("pickup_count:Q", title="Trip Count", scale=alt.Scale(scheme="goldred")),
            tooltip=[
                "day_name",
                "hour",
                alt.Tooltip("pickup_count:Q", format=","),
                alt.Tooltip("median_duration:Q", format=".1f", title="Median Min"),
            ],
        )
        .properties(height=350)
    )

    heatmap_duration = (
        alt.Chart(heat)
        .mark_rect()
        .encode(
            x=alt.X("hour:O", title="Hour of Day"),
            y=alt.Y("day_name:O", title="Day of Week", sort=days),
            color=alt.Color("median_duration:Q", title="Median Duration (min)", scale=alt.Scale(scheme="blues")),
            tooltip=[
                "day_name",
                "hour",
                alt.Tooltip("pickup_count:Q", format=",", title="Trip Count"),
                alt.Tooltip("median_duration:Q", format=".1f", title="Median Min"),
            ],
        )
        .properties(height=350)
    )

    hc1, hc2 = st.columns(2)
    with hc1:
        st.altair_chart(heatmap_counts, use_container_width=True)
    with hc2:
        st.altair_chart(heatmap_duration, use_container_width=True)

    st.subheader("Rainfall Impact on Trip Duration")
    st.caption("Boxplots of trip duration by rainfall bucket.")
    buckets = [-0.01, 0, 2, 5, float("inf")]
    labels = ["0 mm", "0–2 mm", "2–5 mm", ">5 mm"]
    df["rainfall_bucket"] = pd.cut(
        df["rainfall_mm"],
        bins=buckets,
        labels=labels,
        include_lowest=True,
        right=True,
    )
    rain_data = df.dropna(subset=["rainfall_bucket"])
    rain_summary = (
        rain_data.groupby("rainfall_bucket", observed=True)
        .agg(
            trips=("duration_min", "size"),
            median_duration_min=("duration_min", "median"),
            q1_duration_min=("duration_min", lambda x: x.quantile(0.25)),
            q3_duration_min=("duration_min", lambda x: x.quantile(0.75)),
            mean_duration_min=("duration_min", "mean"),
        )
        .reset_index()
    )
    rain_summary[["median_duration_min", "mean_duration_min", "q1_duration_min", "q3_duration_min"]] = \
        rain_summary[["median_duration_min", "mean_duration_min", "q1_duration_min", "q3_duration_min"]].round(2)
    rain_table = rain_summary.rename(
        columns={
            "rainfall_bucket": "Rainfall",
            "trips": "Trips",
            "median_duration_min": "Median Duration (min)",
            "q1_duration_min": "Q1 Duration (min)",
            "q3_duration_min": "Q3 Duration (min)",
            "mean_duration_min": "Mean Duration (min)",
        }
    ).reset_index(drop=True)
    st.dataframe(rain_table, use_container_width=True, hide_index=True)


    st.subheader("2024 vs 2025 Comparison")
    st.caption("Monthly trip counts by year for the current filters.")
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
