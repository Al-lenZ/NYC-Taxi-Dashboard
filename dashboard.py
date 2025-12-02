import pandas as pd
import streamlit as st

from data_loader import SUPPORTED_TAXI_TYPES, available_date_bounds, list_data_files

st.set_page_config(page_title="TLC Trip Dashboard", layout="wide")

st.header("NYC Taxi Trips Dashboard")
st.markdown(
    "This Streamlit app follows the TLC proposal: Yellow and Green taxis only, "
    "covering trips from 2024-01 through 2025-09. Use the sidebar to open the Temporal, "
    "Spatial, Economic, and Prediction pages."
)

files = list_data_files()
min_date, max_date = available_date_bounds(files)

if files.empty:
    st.error("No Parquet trip files found in the data directory.")
else:
    st.markdown("Available monthly files:")
    preview = files.copy()
    preview["month"] = pd.to_datetime(preview["month"]).dt.strftime("%Y-%m")
    preview = preview.rename(
        columns={
            "taxi_type": "Taxi type",
            "month": "Month",
            "path": "File",
        }
    )
    st.dataframe(preview, hide_index=True, use_container_width=True)

st.markdown(
    f"Scoped date range: **{min_date.date()}** to **{max_date.date()}** "
    f"for taxi types {', '.join(SUPPORTED_TAXI_TYPES)}."
)

# TODO: add a lightweight data dictionary/reference section if needed.
