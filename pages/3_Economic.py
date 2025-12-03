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

if df.empty:
    st.info("No trips for the current filters.")
else:
    # Calculate other charges
    df["other_charges"] = df["total_amount"] - df["fare_amount"] - df["tip_amount"]
    df["year"] = df["pickup_datetime"].dt.year
    df["hour"] = df["pickup_datetime"].dt.hour

    st.subheader("2024 vs 2025 Comparison")
    year_comp = (
        df.groupby("year", as_index=False)
        .agg(
            avg_total=("total_amount", "mean"),
            avg_fare=("fare_amount", "mean"),
            avg_tip=("tip_amount", "mean"),
            avg_other=("other_charges", "mean"),
            trip_count=("year", "size"),
        )
    )

    comp_melted = year_comp.melt(
        id_vars=["year"],
        value_vars=["avg_total", "avg_fare", "avg_tip", "avg_other"],
        var_name="metric",
        value_name="amount"
    )
    comp_melted["metric"] = comp_melted["metric"].str.replace("avg_", "").str.capitalize()

    compare_chart = (
        alt.Chart(comp_melted)
        .mark_bar()
        .encode(
            x=alt.X("year:N", title="Year"),
            y=alt.Y("amount:Q", title="Average Amount ($)"),
            color=alt.Color("metric:N", scale=alt.Scale(scheme="category10")),
            column=alt.Column("metric:N", title=""),
            tooltip=[
                alt.Tooltip("year:N", title="Year"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("amount:Q", title="Amount ($)", format=".2f"),
            ],
        )
        .properties(height=300, width=150)
    )
    st.altair_chart(compare_chart)

    st.subheader("Tip Patterns by Pickup Hour")
    tip_hour = (
        df.groupby("hour", as_index=False)
        .agg(
            avg_tip=("tip_amount", "mean"),
            tip_rate=("tip_amount", lambda x: (x > 0).mean() * 100),
            trip_count=("hour", "size"),
        )
        .sort_values("hour")
    )

    tip_chart = (
        alt.Chart(tip_hour)
        .mark_line(point=True)
        .encode(
            x=alt.X("hour:O", title="Pickup Hour", sort="ascending"),
            y=alt.Y("avg_tip:Q", title="Average Tip ($)"),
            tooltip=[
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("avg_tip:Q", title="Avg Tip ($)", format=".2f"),
                alt.Tooltip("tip_rate:Q", title="Tip Rate (%)", format=".1f"),
                alt.Tooltip("trip_count:Q", title="Trip Count", format=","),
            ],
        )
        .properties(height=350, width=600)
    )
    st.altair_chart(tip_chart)

    st.subheader("Tip Patterns by Passenger Count")
    tip_passenger = (
        df.groupby("passenger_count", as_index=False)
        .agg(
            avg_tip=("tip_amount", "mean"),
            tip_rate=("tip_amount", lambda x: (x > 0).mean() * 100),
            trip_count=("passenger_count", "size"),
        )
        .sort_values("passenger_count")
    )

    tip_passenger_chart = (
        alt.Chart(tip_passenger)
        .mark_bar()
        .encode(
            x=alt.X("passenger_count:O", title="Passenger Count"),
            y=alt.Y("avg_tip:Q", title="Average Tip ($)"),
            color=alt.Color("tip_rate:Q", scale=alt.Scale(scheme="goldred")),
            tooltip=[
                alt.Tooltip("passenger_count:O", title="Passengers"),
                alt.Tooltip("avg_tip:Q", title="Avg Tip ($)", format=".2f"),
                alt.Tooltip("tip_rate:Q", title="Tip Rate (%)", format=".1f"),
                alt.Tooltip("trip_count:Q", title="Trip Count", format=","),
            ],
        )
        .properties(height=350, width=600)
    )
    st.altair_chart(tip_passenger_chart)

# st.markdown(
#     """
#     TODOs from the proposal:
#     - Break down total_amount into fare, surcharges, tips, tolls.
#     - Compare distributions (counts and shares) between 2024 and 2025 by zone/time window.
#     - Add tip patterns by passenger count and pickup hour with shared filters.
#     """
# )
