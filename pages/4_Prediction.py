import pickle
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from data_loader import load_taxi_zones

st.set_page_config(page_title="TLC Trip Prediction", layout="wide")

# Load models
MODELS_DIR = Path("models")


@st.cache_resource
def load_models():
    """Load trained prediction models."""
    models = {}
    
    duration_path = MODELS_DIR / "duration_model.pkl"
    fare_path = MODELS_DIR / "fare_model.pkl"
    
    if duration_path.exists():
        with open(duration_path, 'rb') as f:
            models['duration'] = pickle.load(f)
    
    if fare_path.exists():
        with open(fare_path, 'rb') as f:
            models['fare'] = pickle.load(f)
    
    return models


def predict_trip(models, pu_location, do_location, pickup_time, passenger_count, rainfall):
    """Make predictions for a trip."""
    if not models:
        return None, None
    
    # Prepare features
    hour = pickup_time.hour
    day_of_week = pickup_time.weekday()
    month = pickup_time.month
    
    features_dict = {
        'PULocationID': pu_location,
        'DOLocationID': do_location,
        'hour': hour,
        'day_of_week': day_of_week,
        'month': month,
        'passenger_count': passenger_count,
        'rainfall_mm': rainfall
    }
    
    # Duration prediction
    duration_pred = None
    if 'duration' in models:
        X_duration = pd.DataFrame([features_dict])[models['duration']['features']]
        duration_pred = float(models['duration']['model'].predict(X_duration)[0])
    
    # Fare prediction (remember to transform back from log)
    fare_pred = None
    if 'fare' in models:
        X_fare = pd.DataFrame([features_dict])[models['fare']['features']]
        fare_log = models['fare']['model'].predict(X_fare)[0]
        fare_pred = float(np.expm1(fare_log))
    
    return duration_pred, fare_pred


# Page layout
st.title("Trip Prediction")
st.markdown(
    """
    Predict trip duration and cost using **XGBoost** models trained on historical NYC taxi data.
    
    **Models trained on**: Yellow taxi trips from January 2025
    """
)

# Load models
models = load_models()

if not models:
    st.error("Models not found! Please train models first by running: `python train_models.py`")
    st.info(
        """
        **Steps to train models:**
        1. Make sure you have data in the `data/` folder
        2. Run: `python train_models.py`
        3. Refresh this page
        """
    )
    st.stop()

st.success(f"Loaded {len(models)} trained model(s)")

# Load zone data for dropdowns
zones_gdf = load_taxi_zones()
if not zones_gdf.empty and 'zone' in zones_gdf.columns:
    zone_options = sorted(zones_gdf['zone'].unique())
    zone_to_id = dict(zip(zones_gdf['zone'], zones_gdf['PULocationID']))
else:
    # Fallback to numeric IDs
    zone_options = list(range(1, 264))
    zone_to_id = {str(z): z for z in zone_options}

# Input form
st.markdown("---")
st.subheader("Trip Details")

col1, col2, col3 = st.columns(3)

with col1:
    pickup_date = st.date_input(
        "Pickup Date",
        value=datetime.now().date(),
        min_value=datetime(2024, 1, 1).date(),
        max_value=datetime(2025, 12, 31).date()
    )
    
    pickup_time_input = st.time_input(
        "Pickup Time",
        value=datetime.now().time()
    )
    
    pickup_datetime = datetime.combine(pickup_date, pickup_time_input)

with col2:
    if isinstance(zone_options[0], str):
        pu_zone = st.selectbox(
            "Pickup Zone",
            options=zone_options,
            index=zone_options.index("Murray Hill") if "Murray Hill" in zone_options else 0
        )
        pu_location_id = zone_to_id[pu_zone]
    else:
        pu_location_id = st.selectbox("Pickup Location ID", options=zone_options, index=0)
    
    if isinstance(zone_options[0], str):
        do_zone = st.selectbox(
            "Dropoff Zone",
            options=zone_options,
            index=zone_options.index("JFK Airport") if "JFK Airport" in zone_options else 0
        )
        do_location_id = zone_to_id[do_zone]
    else:
        do_location_id = st.selectbox("Dropoff Location ID", options=zone_options, index=0)

with col3:
    passenger_count = st.number_input(
        "Passenger Count",
        min_value=1,
        max_value=6,
        value=1
    )
    
    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=50.0,
        value=0.0,
        step=0.5,
        help="Leave at 0 for no rain"
    )

# Predict button
if st.button("Predict Trip", type="primary", use_container_width=True):
    with st.spinner("Making predictions..."):
        duration_pred, fare_pred = predict_trip(
            models,
            pu_location_id,
            do_location_id,
            pickup_datetime,
            passenger_count,
            rainfall
        )
    
    if duration_pred is not None and fare_pred is not None:
        # Display results
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "Estimated Duration",
                f"{duration_pred:.1f} min",
                help="Predicted trip duration in minutes"
            )
        
        with col2:
            st.metric(
                "Estimated Cost",
                f"${fare_pred:.2f}",
                help="Predicted total amount"
            )
        
        with col3:
            estimated_arrival = pickup_datetime + timedelta(minutes=duration_pred)
            st.metric(
                "Estimated Arrival",
                estimated_arrival.strftime("%I:%M %p"),
                help="Predicted arrival time"
            )
        
        # Uncertainty bands (rough estimate: ±20% for demo)
        st.markdown("---")
        st.subheader("Prediction Confidence")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Duration Range (±20%)**")
            duration_lower = duration_pred * 0.8
            duration_upper = duration_pred * 1.2
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=['Lower', 'Predicted', 'Upper'],
                y=[duration_lower, duration_pred, duration_upper],
                marker_color=['lightblue', 'blue', 'lightblue'],
                text=[f"{duration_lower:.1f}", f"{duration_pred:.1f}", f"{duration_upper:.1f}"],
                textposition='auto'
            ))
            fig.update_layout(
                yaxis_title="Duration (minutes)",
                showlegend=False,
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Cost Range (±20%)**")
            fare_lower = fare_pred * 0.8
            fare_upper = fare_pred * 1.2
            
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=['Lower', 'Predicted', 'Upper'],
                y=[fare_lower, fare_pred, fare_upper],
                marker_color=['lightgreen', 'green', 'lightgreen'],
                text=[f"${fare_lower:.2f}", f"${fare_pred:.2f}", f"${fare_upper:.2f}"],
                textposition='auto'
            ))
            fig.update_layout(
                yaxis_title="Total Amount ($)",
                showlegend=False,
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Trip summary
        st.markdown("---")
        st.subheader("Trip Summary")
        
        if isinstance(zone_options[0], str):
            summary_text = f"""
            - **Route**: {pu_zone} → {do_zone}
            - **Pickup Time**: {pickup_datetime.strftime("%B %d, %Y at %I:%M %p")}
            - **Passengers**: {passenger_count}
            - **Weather**: {"Rainy" if rainfall > 0 else "Clear"} ({rainfall} mm)
            - **Estimated Duration**: {duration_pred:.1f} minutes ({duration_lower:.1f} - {duration_upper:.1f} min)
            - **Estimated Cost**: ${fare_pred:.2f} (${fare_lower:.2f} - ${fare_upper:.2f})
            """
        else:
            summary_text = f"""
            - **Route**: Zone {pu_location_id} → Zone {do_location_id}
            - **Pickup Time**: {pickup_datetime.strftime("%B %d, %Y at %I:%M %p")}
            - **Passengers**: {passenger_count}
            - **Weather**: {"Rainy" if rainfall > 0 else "Clear"} ({rainfall} mm)
            - **Estimated Duration**: {duration_pred:.1f} minutes ({duration_lower:.1f} - {duration_upper:.1f} min)
            - **Estimated Cost**: ${fare_pred:.2f} (${fare_lower:.2f} - ${fare_upper:.2f})
            """
        
        st.markdown(summary_text)

# Model info sidebar
with st.sidebar:
    st.markdown("### Model Information")
    
    if 'duration' in models:
        st.markdown("**Duration Model**")
        st.markdown("- Algorithm: XGBoost")
        st.markdown("- Target: Trip duration (minutes)")
        st.markdown(f"- Features: {len(models['duration']['features'])}")
    
    if 'fare' in models:
        st.markdown("**Fare Model**")
        st.markdown("- Algorithm: XGBoost")
        st.markdown("- Target: Total amount (log-transformed)")
        st.markdown(f"- Features: {len(models['fare']['features'])}")
    
    st.markdown("---")
    st.markdown("### Features Used")
    st.markdown("""
    - Pickup/Dropoff Location IDs
    - Hour of day
    - Day of week
    - Month
    - Passenger count
    - Rainfall amount
    """)
