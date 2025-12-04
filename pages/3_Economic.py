import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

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
    df["other_charges"] = df["total_amount"] - df["fare_amount"] - df["tip_amount"]
    df["year"] = df["pickup_datetime"].dt.year
    df["hour"] = df["pickup_datetime"].dt.hour.astype(int)

    years_in_data = df["year"].unique()
    has_2024 = 2024 in years_in_data
    has_2025 = 2025 in years_in_data

    if has_2024 and has_2025:
        st.subheader("2024 vs 2025 Comparison")
        
        charts = []
        metrics_map = {
            "Total": "total_amount",
            "Fare": "fare_amount",
            "Tip": "tip_amount",
            "Other": "other_charges"
        }
        
        for metric, col_name in metrics_map.items():
            metric_data = df[[col_name, "year"]].copy()
            metric_data = metric_data[metric_data[col_name] >= 0]
            
            max_val = metric_data[col_name].quantile(0.95)
            if pd.isna(max_val) or max_val <= 0:
                max_val = metric_data[col_name].max()
            
            chart_parts = []
            x_range = np.linspace(0, max_val, 200)
            
            for year, color in [(2024, "#1f77b4"), (2025, "#ff7f0e")]:
                year_data = metric_data[metric_data["year"] == year][col_name].values
                
                if len(year_data) >= 2:
                    try:
                        kde = stats.gaussian_kde(year_data)
                        density = kde(x_range)
                        density = density / density.max()
                        
                        density_df = pd.DataFrame({
                            "amount": x_range,
                            "density": density
                        })
                        
                        if year == 2024:
                            chart = (
                                alt.Chart(density_df)
                                .transform_calculate(density="-datum.density")
                                .mark_area(orient="horizontal", opacity=0.7)
                                .encode(
                                    y=alt.Y("amount:Q", title="Amount ($)" if metric == "Total" else ""),
                                    x=alt.X("density:Q", title=None, axis=alt.Axis(labels=False, values=[0], grid=False, ticks=True)),
                                    color=alt.value(color),
                                )
                            )
                        else:
                            chart = (
                                alt.Chart(density_df)
                                .mark_area(orient="horizontal", opacity=0.7)
                                .encode(
                                    y=alt.Y("amount:Q", title="Amount ($)" if metric == "Total" else ""),
                                    x=alt.X("density:Q", title=None, axis=alt.Axis(labels=False, values=[0], grid=False, ticks=True)),
                                    color=alt.value(color),
                                )
                            )
                        chart_parts.append(chart)
                    except:
                        continue
            
            if chart_parts:
                chart = alt.layer(*chart_parts).properties(height=300, width=150, title=metric).resolve_scale(x="shared", y="shared")
                charts.append(chart)
        
        if charts:
            violin_chart = alt.hconcat(*charts, spacing=20)
            st.altair_chart(violin_chart)

    st.subheader("Tip Patterns by Pickup Hour")
    
    tip_hour = (
        df.groupby("hour", as_index=False)
        .agg(
            avg_tip=("tip_amount", "mean"),
            std_tip=("tip_amount", "std"),
            tip_rate=("tip_amount", lambda x: (x > 0).mean() * 100),
            trip_count=("hour", "size"),
        )
        .sort_values("hour")
    )
    tip_hour["upper"] = tip_hour["avg_tip"] + tip_hour["std_tip"]
    tip_hour["lower"] = tip_hour["avg_tip"] - tip_hour["std_tip"]

    area = (
        alt.Chart(tip_hour)
        .mark_area(opacity=0.3, color="#1f77b4")
        .encode(
            x=alt.X("hour:Q", title="Pickup Hour", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("lower:Q", title="Average Tip ($)"),
            y2=alt.Y2("upper:Q"),
        )
    )
    
    line = (
        alt.Chart(tip_hour)
        .mark_line(point=True, color="#1f77b4")
        .encode(
            x=alt.X("hour:Q", title="Pickup Hour", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("avg_tip:Q", title="Average Tip ($)"),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour", format=".0f"),
                alt.Tooltip("avg_tip:Q", title="Avg Tip ($)", format=".2f"),
                alt.Tooltip("std_tip:Q", title="Std Dev ($)", format=".2f"),
                alt.Tooltip("tip_rate:Q", title="Tip Rate (%)", format=".1f"),
                alt.Tooltip("trip_count:Q", title="Trip Count", format=","),
            ],
        )
    )
    
    tip_chart = (area + line).properties(height=350, width=600)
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

