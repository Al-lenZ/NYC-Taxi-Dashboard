"""
Train prediction models for trip duration and total amount.
Usage: python train_models.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_loader import load_trip_data, MIN_DATE, MAX_DATE

# Configuration
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def prepare_features(df):
    """
    Extract features for prediction.
    Features: PULocationID, DOLocationID, hour, day_of_week, passenger_count, rainfall_mm
    """
    features = df.copy()
    
    # Extract temporal features
    features['day_of_week'] = pd.to_datetime(features['pickup_datetime']).dt.dayofweek
    features['month'] = pd.to_datetime(features['pickup_datetime']).dt.month
    
    # Select feature columns
    feature_cols = [
        'PULocationID', 'DOLocationID', 'hour', 'day_of_week', 
        'month', 'passenger_count', 'rainfall_mm'
    ]
    
    X = features[feature_cols].copy()
    
    # Fill any remaining NaN values
    X = X.fillna(0)
    
    return X, feature_cols


def train_duration_model(df):
    """Train XGBoost model for trip duration prediction."""
    print("\n" + "="*60)
    print("Training Duration Prediction Model")
    print("="*60)
    
    X, feature_cols = prepare_features(df)
    y = df['duration_min'].values
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    
    # Train XGBoost model
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    print("\nTraining model...")
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    print("\n--- Training Set Performance ---")
    print(f"MAE:  {mean_absolute_error(y_train, y_pred_train):.2f} minutes")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):.2f} minutes")
    print(f"R²:   {r2_score(y_train, y_pred_train):.4f}")
    
    print("\n--- Test Set Performance ---")
    print(f"MAE:  {mean_absolute_error(y_test, y_pred_test):.2f} minutes")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.2f} minutes")
    print(f"R²:   {r2_score(y_test, y_pred_test):.4f}")
    
    # Feature importance
    print("\n--- Feature Importance ---")
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importance_df.to_string(index=False))
    
    return model, feature_cols


def train_fare_model(df):
    """Train XGBoost model for total amount prediction (log-transformed)."""
    print("\n" + "="*60)
    print("Training Total Amount Prediction Model")
    print("="*60)
    
    X, feature_cols = prepare_features(df)
    
    # Log transform the target to handle skewness
    y = np.log1p(df['total_amount'].values)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    
    # Train XGBoost model
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    print("\nTraining model...")
    model.fit(X_train, y_train)
    
    # Evaluate (transform back to original scale)
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    y_train_orig = np.expm1(y_train)
    y_test_orig = np.expm1(y_test)
    y_pred_train_orig = np.expm1(y_pred_train)
    y_pred_test_orig = np.expm1(y_pred_test)
    
    print("\n--- Training Set Performance ---")
    print(f"MAE:  ${mean_absolute_error(y_train_orig, y_pred_train_orig):.2f}")
    print(f"RMSE: ${np.sqrt(mean_squared_error(y_train_orig, y_pred_train_orig)):.2f}")
    print(f"R²:   {r2_score(y_train_orig, y_pred_train_orig):.4f}")
    
    print("\n--- Test Set Performance ---")
    print(f"MAE:  ${mean_absolute_error(y_test_orig, y_pred_test_orig):.2f}")
    print(f"RMSE: ${np.sqrt(mean_squared_error(y_test_orig, y_pred_test_orig)):.2f}")
    print(f"R**R:   {r2_score(y_test_orig, y_pred_test_orig):.4f}")
    
    # Feature importance
    print("\n--- Feature Importance ---")
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(importance_df.to_string(index=False))
    
    return model, feature_cols


def main():
    """Main training pipeline."""
    print("="*60)
    print("NYC Taxi Trip Prediction Model Training")
    print("="*60)
    
    # Load data (using 2025-01 for training)
    print("\nLoading training data...")
    start_date = pd.Timestamp("2025-01-01")
    end_date = pd.Timestamp("2025-01-31")
    
    df = load_trip_data(
        start_date, 
        end_date, 
        taxi_types="Yellow",
        include_weather=True
    )
    
    if df.empty:
        print("ERROR: No data loaded. Make sure yellow_tripdata_2025-01.parquet is in data/ folder.")
        return
    
    print(f"Loaded {len(df):,} trips")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Train duration model
    duration_model, duration_features = train_duration_model(df)
    
    # Save duration model
    duration_model_path = MODELS_DIR / "duration_model.pkl"
    with open(duration_model_path, 'wb') as f:
        pickle.dump({
            'model': duration_model,
            'features': duration_features
        }, f)
    print(f"Duration model saved to {duration_model_path}")
    
    # Train fare model
    fare_model, fare_features = train_fare_model(df)
    
    # Save fare model
    fare_model_path = MODELS_DIR / "fare_model.pkl"
    with open(fare_model_path, 'wb') as f:
        pickle.dump({
            'model': fare_model,
            'features': fare_features
        }, f)
    print(f"Fare model saved to {fare_model_path}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run: streamlit run dashboard.py")
    print("2. Navigate to the 'Prediction' tab")
    print("3. Make predictions using the trained models")


if __name__ == "__main__":
    main()

