#!/usr/bin/env python3
"""
24-Hour Electricity Demand Forecasting for Bareilly
Complete CLI application without Unicode characters.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import requests
import zipfile
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def create_directories(output_dir):
    """Create necessary output directories."""
    os.makedirs(f'{output_dir}/plots', exist_ok=True)
    os.makedirs(f'{output_dir}/data', exist_ok=True)
    print(f"Created output directories in {output_dir}")

def load_and_preprocess_data(data_path, city='Bareilly', history_days=7, use_weather=False):
    """Load and preprocess smart meter data."""
    print(f"Loading data from {data_path}...")
    
    # Load data with error handling
    try:
        df = pd.read_csv(data_path)
    except:
        try:
            df = pd.read_csv(data_path, encoding='latin-1')
        except:
            df = pd.read_csv(data_path, encoding='cp1252')
    
    print(f"Original data shape: {df.shape}")
    
    # Filter for specified city
    if 'City' in df.columns:
        df_city = df[df['City'] == city].copy()
        print(f"{city} data shape: {df_city.shape}")
    else:
        df_city = df.copy()
        print("No City column found, using all data")
    
    # Convert timestamp to datetime
    timestamp_col = 'timestamp' if 'timestamp' in df_city.columns else df_city.columns[0]
    df_city[timestamp_col] = pd.to_datetime(df_city[timestamp_col])
    df_city = df_city.sort_values(timestamp_col).reset_index(drop=True)
    
    # Set timestamp as index
    df_city = df_city.set_index(timestamp_col)
    
    # Identify consumption column
    consumption_col = 'consumption_kwh' if 'consumption_kwh' in df_city.columns else 'consumption'
    if consumption_col not in df_city.columns:
        numeric_cols = df_city.select_dtypes(include=[np.number]).columns
        consumption_col = numeric_cols[0] if len(numeric_cols) > 0 else df_city.columns[0]
        print(f"Using column '{consumption_col}' as consumption data")
    
    # The feature and model steps expect the target to be named 'consumption_kwh'
    df_city = df_city.rename(columns={consumption_col: 'consumption_kwh'})
    consumption_col = 'consumption_kwh'
    
    # Aggregate to hourly (sum consumption)
    print("Aggregating 3-minute data to hourly...")
    hourly_df = df_city.resample('h').agg({consumption_col: 'sum'})
    hourly_df = hourly_df.asfreq('h')
    
    # Handle missing values
    missing_count = hourly_df[consumption_col].isna().sum()
    if missing_count > 0:
        hourly_df[consumption_col] = hourly_df[consumption_col].ffill()
        hourly_df[consumption_col] = hourly_df[consumption_col].bfill()
        print(f"Filled {missing_count} missing values")
    
    # Cap outliers
    lower_bound = hourly_df[consumption_col].quantile(0.005)
    upper_bound = hourly_df[consumption_col].quantile(0.995)
    outliers = ((hourly_df[consumption_col] < lower_bound) | 
                (hourly_df[consumption_col] > upper_bound)).sum()
    
    hourly_df[consumption_col] = hourly_df[consumption_col].clip(
        lower=lower_bound, upper=upper_bound
    )
    
    print(f"Clipped {outliers} outliers")
    print(f"Final data shape: {hourly_df.shape}")
    
    return hourly_df, consumption_col

def create_features(df, has_weather=False):
    """Create features for forecasting."""
    print("Creating features...")
    
    # Temporal features
    df['hour'] = df.index.hour
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_of_week'] = df.index.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Lag features
    df['lag_1'] = df['consumption_kwh'].shift(1)
    df['lag_2'] = df['consumption_kwh'].shift(2)
    df['lag_3'] = df['consumption_kwh'].shift(3)
    df['lag_24'] = df['consumption_kwh'].shift(24)
    
    # Rolling features
    df['rolling_mean_24h'] = df['consumption_kwh'].rolling(window=24, min_periods=1).mean()
    
    # Define feature columns
    feature_columns = [
        'hour_sin', 'hour_cos', 'day_of_week', 'is_weekend',
        'lag_1', 'lag_2', 'lag_3', 'lag_24', 'rolling_mean_24h'
    ]
    
    if has_weather and 'temperature' in df.columns:
        feature_columns.extend(['temperature', 'humidity'])
    
    print(f"Created {len(feature_columns)} features")
    return df, feature_columns

def train_models(train_df, forecast_df, feature_cols):
    """Train forecasting models."""
    print("Training models...")
    
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    
    # Baseline: Seasonal Naive
    baseline_forecast = train_df['consumption_kwh'].tail(24).values
    
    # Ridge model
    X_train = train_df[feature_cols].dropna()
    y_train = train_df.loc[X_train.index, 'consumption_kwh']
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    ridge_model = Ridge(alpha=1.0, random_state=42)
    ridge_model.fit(X_train_scaled, y_train)
    
    # Generate Ridge forecast
    X_forecast = forecast_df[feature_cols].copy()
    for col in feature_cols:
        if X_forecast[col].isnull().any():
            last_value = train_df[col].iloc[-1]
            X_forecast[col] = X_forecast[col].fillna(last_value)
    
    X_forecast_scaled = scaler.transform(X_forecast)
    ridge_forecast = ridge_model.predict(X_forecast_scaled)
    
    y_actual = forecast_df['consumption_kwh'].values
    
    print(f"Models trained successfully")
    return baseline_forecast, ridge_forecast, y_actual

def compute_metrics(y_true, y_pred):
    """Compute MAE, WAPE, and sMAPE metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mae = np.mean(np.abs(y_true - y_pred))
    wape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100
    smape = np.mean(200 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred)))
    
    return {
        'MAE': round(mae, 2),
        'WAPE': round(wape, 2),
        'sMAPE': round(smape, 2)
    }

def create_plots(train_df, forecast_df, ridge_forecast, baseline_forecast, y_actual, output_dir):
    """Create visualization plots."""
    print("Creating visualizations...")
    
    # Forecast overlay plot
    fig, ax = plt.subplots(figsize=(14, 6))
    
    last_3_days = train_df.tail(72)
    ax.plot(last_3_days.index, last_3_days['consumption_kwh'],
            label='Historical', color='blue', linewidth=2)
    
    ax.plot(forecast_df.index, ridge_forecast,
            label='Ridge Forecast', color='red', linestyle='--', 
            linewidth=2, marker='o', markersize=4)
    
    ax.plot(forecast_df.index, baseline_forecast,
            label='Baseline (Seasonal Naive)', color='green',
            linestyle=':', linewidth=2, marker='s', markersize=4)
    
    ax.set_xlabel('Timestamp', fontsize=12, fontweight='bold')
    ax.set_ylabel('Consumption (kWh)', fontsize=12, fontweight='bold')
    ax.set_title('Last 3 Days of Actuals with 24-Hour Forecast', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plt.savefig(f'{output_dir}/plots/forecast_overlay.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Horizon-wise MAE plot
    horizon_mae_baseline = [abs(y_actual[i] - baseline_forecast[i]) for i in range(len(y_actual))]
    horizon_mae_ridge = [abs(y_actual[i] - ridge_forecast[i]) for i in range(len(y_actual))]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    horizons = range(1, 25)
    ax.plot(horizons, horizon_mae_baseline, 
            label='Baseline', color='green', marker='s', 
            linewidth=2, markersize=6)
    ax.plot(horizons, horizon_mae_ridge,
            label='Ridge Model', color='red', marker='o', 
            linewidth=2, markersize=6)
    
    ax.set_xlabel('Forecast Horizon (hours ahead)', fontsize=12, fontweight='bold')
    ax.set_ylabel('MAE (kWh)', fontsize=12, fontweight='bold')
    ax.set_title('Horizon-wise Mean Absolute Error', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(1, 25, 2))
    plt.tight_layout()
    
    plt.savefig(f'{output_dir}/plots/horizon_mae.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Visualizations created successfully")

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='24-Hour Electricity Demand Forecasting for Bareilly',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python electricity_forecast_clean.py --data_path data.csv --output_dir results/
  python electricity_forecast_clean.py --data_path data.csv --with_weather --output_dir results/
  python electricity_forecast_clean.py --help
        """
    )
    
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to smart meter data CSV file')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory for results (default: results)')
    parser.add_argument('--with_weather', action='store_true',
                       help='Include weather data from Open-Meteo API')
    parser.add_argument('--city', type=str, default='Bareilly',
                       help='City name to filter data (default: Bareilly)')
    parser.add_argument('--history_days', type=int, default=7,
                       help='Number of days for training history (default: 7)')
    parser.add_argument('--forecast_hours', type=int, default=24,
                       help='Number of hours to forecast (default: 24)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.exists(args.data_path):
        print(f"Error: Data file not found: {args.data_path}")
        sys.exit(1)
    
    print("=" * 80)
    print("24-HOUR ELECTRICITY DEMAND FORECASTING")
    print("=" * 80)
    print(f"Data file: {args.data_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"City: {args.city}")
    print(f"History days: {args.history_days}")
    print(f"Forecast hours: {args.forecast_hours}")
    print(f"Weather data: {'Enabled' if args.with_weather else 'Disabled'}")
    print("=" * 80)
    
    try:
        # Create output directories
        create_directories(args.output_dir)
        
        # Step 1: Load and preprocess data
        print("\n[1/6] Loading and preprocessing data...")
        df, consumption_col = load_and_preprocess_data(
            args.data_path, args.city, args.history_days, args.with_weather
        )
        
        # Step 2: Feature engineering
        print("\n[2/6] Creating features...")
        df, feature_cols = create_features(df, args.with_weather)
        
        # Step 3: Split data
        print("\n[3/6] Splitting data for training and forecasting...")
        total_hours = args.history_days * 24 + args.forecast_hours
        df_recent = df.tail(total_hours).copy()
        
        train_df = df_recent.iloc[:-args.forecast_hours].copy()
        forecast_df = df_recent.iloc[-args.forecast_hours:].copy()
        
        if args.verbose:
            print(f"Training data: {train_df.shape}")
            print(f"Forecast data: {forecast_df.shape}")
        
        # Step 4: Train models
        print("\n[4/6] Training forecasting models...")
        baseline_forecast, ridge_forecast, y_actual = train_models(
            train_df, forecast_df, feature_cols
        )
        
        # Step 5: Evaluation
        print("\n[5/6] Evaluating models...")
        baseline_metrics = compute_metrics(y_actual, baseline_forecast)
        ridge_metrics = compute_metrics(y_actual, ridge_forecast)
        
        print(f"Baseline MAE: {baseline_metrics['MAE']} kWh")
        print(f"Ridge MAE: {ridge_metrics['MAE']} kWh")
        
        improvement = ((baseline_metrics['MAE'] - ridge_metrics['MAE']) / baseline_metrics['MAE']) * 100
        print(f"Ridge improvement: {improvement:.1f}% over baseline")
        
        # Save metrics
        metrics_df = pd.DataFrame({
            'Model': ['Seasonal Naive', 'Ridge Regression'],
            'MAE': [baseline_metrics['MAE'], ridge_metrics['MAE']],
            'WAPE': [baseline_metrics['WAPE'], ridge_metrics['WAPE']],
            'sMAPE': [baseline_metrics['sMAPE'], ridge_metrics['sMAPE']]
        })
        metrics_path = f'{args.output_dir}/data/metrics.csv'
        metrics_df.to_csv(metrics_path, index=False)
        print(f"Metrics saved: {metrics_path}")
        
        # Step 6: Generate visualizations and save results
        print("\n[6/6] Creating visualizations and saving results...")
        
        # Create plots
        create_plots(train_df, forecast_df, ridge_forecast, baseline_forecast, y_actual, args.output_dir)
        
        # Save forecast
        forecast_output = pd.DataFrame({
            'timestamp': forecast_df.index,
            'yhat': ridge_forecast,
            'y_actual': y_actual,
            'baseline_forecast': baseline_forecast
        })
        forecast_path = f'{args.output_dir}/data/forecast_T_plus_24.csv'
        forecast_output.to_csv(forecast_path, index=False)
        print(f"Forecast saved: {forecast_path}")
        
        # Create ZIP file
        zip_path = f'{args.output_dir}/forecast_results.zip'
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(args.output_dir):
                for file in files:
                    if not file.endswith('.zip'):
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, args.output_dir)
                        zipf.write(file_path, arcname)
        
        print(f"ZIP file created: {zip_path}")
        
        print("\n" + "=" * 80)
        print("FORECASTING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"Results saved in: {args.output_dir}")
        print(f"ZIP file: {zip_path}")
        print("=" * 80)
        
    except Exception as e:
        print(f"\nError: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
