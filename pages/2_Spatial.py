import pandas as pd
import streamlit as st
from streamlit.components.v1 import html
import geopandas as gpd
import pydeck as p

from data_loader import (
    SUPPORTED_TAXI_TYPES,
    available_date_bounds,
    list_data_files,
    load_taxi_zones,
    load_trip_data,
)

st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")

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

df = load_trip_data(start_date, end_date, taxi_types=taxi_choice, include_weather=False)

st.caption(f"Loaded {len(df):,} trips for the selected filters.")

if df.empty:
    st.info("No trips for the current filters.")
else:
    zones = load_taxi_zones()
    if zones.empty:
        st.error("Could not find a taxi zone boundary file.")
    else:
        # Ensure zone geometries are in EPSG:4326 once up front
        if zones.crs and zones.crs.to_epsg() != 4326:
            zones = zones.to_crs(epsg=4326)

        agg_pickups = (
            df.groupby("PULocationID", as_index=False)
            .agg(
                pickup_count=("PULocationID", "size"),
                mean_tip=("tip_amount", "mean"),
                median_duration=("duration_min", "median"),
                median_speed=("speed_mph", "median"),
            )
        )

        map_df = zones.merge(agg_pickups, left_on="LocationID", right_on="PULocationID", how="inner").drop(columns=["PULocationID"])
        if map_df.empty:
            st.info("No matching zones for current filters.")
        else:
            st.subheader("Pickup vs Drop-off Choropleths")
            st.caption("Side-by-side counts by origin and destination zones.")
            pickups_map = map_df.explore(
                column="pickup_count",
                legend=True,
                tooltip=["LocationID", "pickup_count"],
                popup=True,
                style_kwds=dict(color="black"),
                cmap="YlOrRd",
                tiles="CartoDB.Positron",
                zoom_start=10,
            )
            drop_agg = (
                df.groupby("DOLocationID", as_index=False)
                .agg(dropoff_count=("DOLocationID", "size"))
            )
            drop_map = zones.merge(drop_agg, left_on="LocationID", right_on="DOLocationID", how="inner").drop(columns=["DOLocationID"])
            drop_choro = drop_map.explore(
                column="dropoff_count",
                legend=True,
                tooltip=["LocationID", "dropoff_count"],
                popup=True,
                style_kwds=dict(color="black"),
                cmap="YlOrRd",
                tiles="CartoDB.Positron",
                zoom_start=10,
            )
            c_map1, c_map2 = st.columns(2)
            with c_map1:
                html(pickups_map._repr_html_(), height=400)
            with c_map2:
                html(drop_choro._repr_html_(), height=400)

            st.subheader("Median Speed by Origin Zone")
            st.caption("Median speed (mph) for trips leaving each pickup zone.")
            speed_choro = map_df.explore(
                column="median_speed",
                legend=True,
                tooltip=["LocationID", "median_speed"],
                popup=True,
                style_kwds=dict(color="black"),
                cmap="YlGnBu",
            )
            html(speed_choro._repr_html_(), height=600)

            st.subheader("Origin-Destination Flows by Zone")
            st.caption("Top 500 flows visualized: Arc width is proportional to trip count. Orange marks origins and red marks destinations.")

            od = (
                df.groupby(["PULocationID", "DOLocationID"], as_index=False)
                .agg(flow_count=("PULocationID", "size"))
                .sort_values("flow_count", ascending=False)
                .head(500)
            )

            od_map = od.merge(
                zones.rename(columns={"LocationID": "PULocationID"})[
                    ["PULocationID", "geometry"]
                ],
                on="PULocationID"
            )
            od_map = od_map.merge(
                zones.rename(columns={"LocationID": "DOLocationID"})[
                    ["DOLocationID", "geometry"]
                ],
                on="DOLocationID",
                suffixes=("_o", "_d"),
            )

            od_map["lon_o"] = od_map["geometry_o"].apply(lambda g: g.centroid.x)
            od_map["lat_o"] = od_map["geometry_o"].apply(lambda g: g.centroid.y)
            od_map["lon_d"] = od_map["geometry_d"].apply(lambda g: g.centroid.x)
            od_map["lat_d"] = od_map["geometry_d"].apply(lambda g: g.centroid.y)


            w_min, w_max = 1, 12
            fmin, fmax = od_map["flow_count"].min(), od_map["flow_count"].max()
            if fmax > fmin:
                od_map["width"] = od_map["flow_count"].apply(
                    lambda x: w_min + (x - fmin) / (fmax - fmin) * (w_max - w_min)
                )
            else:
                od_map["width"] = (w_min + w_max) / 2

            od_vis = od_map[[
                "lon_o",
                "lat_o",
                "lon_d",
                "lat_d",
                "flow_count",
                "PULocationID",
                "DOLocationID",
                "width",
            ]].copy()
            zone_lookup = zones.set_index("LocationID")["zone"].to_dict()
            od_vis["from_zone"] = od_vis["PULocationID"].map(zone_lookup).fillna(od_vis["PULocationID"].astype(str))
            od_vis["to_zone"] = od_vis["DOLocationID"].map(zone_lookup).fillna(od_vis["DOLocationID"].astype(str))
            mid_lat = (od_map["lat_o"].mean() + od_map["lat_d"].mean()) / 2
            mid_lon = (od_map["lon_o"].mean() + od_map["lon_d"].mean()) / 2

            view_state = p.ViewState(
                latitude=mid_lat,
                longitude=mid_lon,
                zoom=11,
                bearing=0,
                pitch=45,
            )

            arc_layer = p.Layer(
                "ArcLayer",
                data=od_vis,
                get_source_position="[lon_o, lat_o]",
                get_target_position="[lon_d, lat_d]",
                get_source_color="[255, 140, 0, 160]",
                get_target_color="[255, 0, 0, 160]",
                get_width="width",
                pickable=True,
                auto_highlight=True,
            )

            scatter_layer = p.Layer(
                "ScatterplotLayer",
                data=od_vis,
                get_position="[lon_o, lat_o]",
                get_radius=50,
                get_fill_color="[255, 0, 0, 160]",
            )

            tooltip = {
                "text": "{from_zone} → {to_zone}\nTrips: {flow_count}"
            }

            deck = p.Deck(
                layers=[arc_layer, scatter_layer],
                initial_view_state=view_state,
                tooltip=tooltip,
                map_provider="carto",
                map_style="light",
            )

            st.pydeck_chart(deck)

            st.subheader("Top 20 Origin-Destination Flows")
            st.caption("Tabular view of the busiest 20 zone pairs by trip count.")

            top_od = od.head(20).copy()
            zone_lookup = (
                zones.set_index("LocationID")[["zone", "borough"]]
                .assign(label=lambda x: x["zone"] + ", " + x["borough"])
                ["label"]
                .to_dict()
            )
            top_od["From Zone"] = top_od["PULocationID"].map(zone_lookup).fillna(top_od["PULocationID"].astype(str))
            top_od["To Zone"] = top_od["DOLocationID"].map(zone_lookup).fillna(top_od["DOLocationID"].astype(str))

            top_od = top_od.rename(columns={"flow_count": "Trips"})
            st.dataframe(
                top_od[["From Zone", "To Zone", "Trips"]],
                use_container_width=True,
                hide_index=True,
            )
