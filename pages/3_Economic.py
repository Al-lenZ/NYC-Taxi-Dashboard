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
        index=1,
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

df = load_trip_data(start_date, end_date, taxi_types=taxi_choice, include_weather=True)

st.caption(f"Loaded {len(df):,} trips for the selected filters.")

if df.empty:
    st.info("No trips for the current filters.")
else:
    df["other_charges"] = df["total_amount"] - df["fare_amount"] - df["tip_amount"]
    df["year"] = df["pickup_datetime"].dt.year
    df["hour"] = df["pickup_datetime"].dt.hour.astype(int)
    df["tip_rate_pct"] = ((df["tip_amount"] / df["fare_amount"]) * 100).clip(lower=0)
    df["year_month"] = df["pickup_datetime"].dt.to_period("M").dt.to_timestamp()

    st.subheader("Tip Patterns by Pickup Hour")
    st.caption("Median tip rate (% of fare) by pickup hour with the interquartile range shaded.")

    tip_hour = (
        df.groupby("hour", as_index=False)
        .agg(
            median_tip_rate=("tip_rate_pct", "median"),
            q1_tip_rate=("tip_rate_pct", lambda x: x.quantile(0.25)),
            q3_tip_rate=("tip_rate_pct", lambda x: x.quantile(0.75)),
            tip_share=("tip_amount", lambda x: (x > 0).mean() * 100),
            trip_count=("hour", "size"),
        )
        .sort_values("hour")
    )

    iqr_band = (
        alt.Chart(tip_hour)
        .mark_area(opacity=0.3, color="#1f77b4")
        .encode(
            x=alt.X("hour:Q", title="Pickup Hour", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("q1_tip_rate:Q", title="Tip Rate (%)"),
            y2=alt.Y2("q3_tip_rate:Q"),
            tooltip=alt.value(None),
        )
    )

    line = (
        alt.Chart(tip_hour)
        .mark_line(point=True, color="#1f77b4")
        .encode(
            x=alt.X("hour:Q", title="Pickup Hour", scale=alt.Scale(domain=[0, 23])),
            y=alt.Y("median_tip_rate:Q", title="Tip Rate (%)"),
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour", format=".0f"),
                alt.Tooltip("median_tip_rate:Q", title="Median Tip Rate (%)", format=".2f"),
                alt.Tooltip("q1_tip_rate:Q", title="25th pct (%)", format=".2f"),
                alt.Tooltip("q3_tip_rate:Q", title="75th pct (%)", format=".2f"),
                alt.Tooltip("tip_share:Q", title="Trips with Tip (%)", format=".1f"),
                alt.Tooltip("trip_count:Q", title="Trip Count", format=","),
            ],
        )
    )

    st.altair_chart(iqr_band + line, use_container_width=True)

    st.subheader("Tip Patterns by Passenger Count")
    st.caption("Median tip rate (% of fare) by passenger count with the interquartile range shown as whiskers.")

    tip_passenger = (
        df.groupby("passenger_count", as_index=False)
        .agg(
            median_tip_rate=("tip_rate_pct", "median"),
            q1_tip_rate=("tip_rate_pct", lambda x: x.quantile(0.25)),
            q3_tip_rate=("tip_rate_pct", lambda x: x.quantile(0.75)),
            tip_share=("tip_amount", lambda x: (x > 0).mean() * 100),
            trip_count=("passenger_count", "size"),
        )
        .sort_values("passenger_count")
    )
    tip_passenger[["q1_tip_rate", "q3_tip_rate"]] = tip_passenger[["q1_tip_rate", "q3_tip_rate"]].clip(lower=0)

    base = alt.Chart(tip_passenger).encode(
        x=alt.X("passenger_count:O", title="Passenger Count")
    )

    bars = base.mark_bar(color="#1f77b4").encode(
        y=alt.Y("median_tip_rate:Q", title="Median Tip Rate (%)"),
        tooltip=[
            alt.Tooltip("passenger_count:O", title="Passengers"),
            alt.Tooltip("median_tip_rate:Q", title="Median Tip Rate (%)", format=".2f"),
            alt.Tooltip("q1_tip_rate:Q", title="25th pct (%)", format=".2f"),
            alt.Tooltip("q3_tip_rate:Q", title="75th pct (%)", format=".2f"),
            alt.Tooltip("tip_share:Q", title="Trips with Tip (%)", format=".1f"),
            alt.Tooltip("trip_count:Q", title="Trip Count", format=","),
        ],
    )

    error_bars = base.mark_rule(color="#1f77b4", strokeWidth=2).encode(
        y=alt.Y("q1_tip_rate:Q", title="Median Tip Rate (%)"),
        y2="q3_tip_rate:Q",
    )

    st.altair_chart(bars + error_bars, use_container_width=True)

    st.subheader("Monthly Fare Component Breakdown")
    st.caption(
        "Average per-trip amounts by month, stacked by fare/tip/other. "
        "Line shows the average total amount per trip for the same months."
    )

    monthly = (
        df.groupby("year_month", as_index=False)
        .agg(
            fare_mean=("fare_amount", "mean"),
            tip_mean=("tip_amount", "mean"),
            other_mean=("other_charges", "mean"),
            total_mean=("total_amount", "mean"),
        )
        .sort_values("year_month")
    )

    if not monthly.empty:
        stacked = (
            monthly.melt(
                id_vars=["year_month", "total_mean"],
                value_vars=["fare_mean", "tip_mean", "other_mean"],
                var_name="component",
                value_name="amount",
            )
            .replace(
                {
                    "fare_mean": "Fare",
                    "tip_mean": "Tip",
                    "other_mean": "Other",
                }
            )
        )

        bars_breakdown = (
            alt.Chart(stacked)
            .mark_bar()
            .encode(
                x=alt.X("year_month:T", title="Month"),
                y=alt.Y("amount:Q", title="Avg Amount per Trip ($)", stack="zero"),
                color=alt.Color(
                    "component:N",
                    title="Component",
                    scale=alt.Scale(domain=["Fare", "Tip", "Other"], range=["#1f77b4", "#fdae6b", "#6baed6"]),
                ),
                tooltip=[
                    alt.Tooltip("year_month:T", title="Month", format="%Y-%m"),
                    alt.Tooltip("component:N", title="Component"),
                    alt.Tooltip("amount:Q", title="Avg Amount ($)", format=".2f"),
                ],
            )
        )

        total_line = (
            alt.Chart(monthly)
            .mark_line(point=True, color="#444")
            .encode(
                x=alt.X("year_month:T", title="Month"),
                y=alt.Y("total_mean:Q", title="Avg Amount per Trip ($)"),
                tooltip=[
                    alt.Tooltip("year_month:T", title="Month", format="%Y-%m"),
                    alt.Tooltip("total_mean:Q", title="Avg Total ($)", format=".2f"),
                ],
            )
        )

        st.altair_chart(bars_breakdown + total_line, use_container_width=True)

    st.subheader("Rainfall Impact on Trip Cost")
    st.caption("Summary statistics of total trip amount under different rainfall buckets.")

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
            trips=("total_amount", "size"),
            median_total=("total_amount", "median"),
            q1_total=("total_amount", lambda x: x.quantile(0.25)),
            q3_total=("total_amount", lambda x: x.quantile(0.75)),
            mean_total=("total_amount", "mean"),
        )
        .reset_index()
    )
    rain_summary[["median_total", "mean_total", "q1_total", "q3_total"]] = \
        rain_summary[["median_total", "mean_total", "q1_total", "q3_total"]].round(2)
    rain_table = rain_summary.rename(
        columns={
            "rainfall_bucket": "Rainfall",
            "trips": "Trips",
            "median_total": "Median Total ($)",
            "q1_total": "Q1 Total ($)",
            "q3_total": "Q3 Total ($)",
            "mean_total": "Mean Total ($)",
        }
    ).reset_index(drop=True)
    st.dataframe(rain_table, use_container_width=True, hide_index=True)

    st.subheader("2024 vs 2025 Comparison")
    st.caption(
        "Mirrored KDE (violin) plots comparing per-trip amounts by year. "
        "Other = total - fare - tip (tolls/fees/taxes). Values above the 95th percentile are clipped."
    )

    charts = []
    metrics_map = {
        "Total": "total_amount",
        "Fare": "fare_amount",
        "Tip": "tip_amount",
        "Other": "other_charges",
    }

    sample_per_year = 100000

    for metric, col_name in metrics_map.items():
        metric_data = df[[col_name, "year"]]
        max_val = metric_data[col_name].quantile(0.95)
        if pd.isna(max_val) or max_val <= 0:
            max_val = metric_data[col_name].max()

        chart_parts = []
        x_range = np.linspace(0, max_val, 200)

        for year, color in [(2024, "#1f77b4"), (2025, "#ff7f0e")]:
            year_data = metric_data[metric_data["year"] == year][col_name]
            if year_data.empty:
                continue
            if len(year_data) > sample_per_year:
                year_data = year_data.sample(sample_per_year, random_state=42)
            year_data = year_data.values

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
                except Exception:
                    continue

        if chart_parts:
            chart = alt.layer(*chart_parts).properties(width=150, title=metric).resolve_scale(x="shared", y="shared")
            charts.append(chart)

    if charts:
        violin_chart = alt.hconcat(*charts, spacing=50)
        st.altair_chart(violin_chart, use_container_width=True)
