"""
Data loading and preprocessing module for smart meter data.
Handles 3-minute to hourly aggregation, missing values, and outliers.
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
import os

class DataLoader:
    """Load and preprocess smart meter data."""
    
    def __init__(self, data_path, city='Bareilly'):
        self.data_path = data_path
        self.city = city
        
    def load_and_aggregate(self):
        """Load 3-minute data and aggregate to hourly."""
        print(f"Loading data from {self.data_path}...")
        
        # Load data with error handling
        try:
            df = pd.read_csv(self.data_path)
        except:
            try:
                df = pd.read_csv(self.data_path, encoding='latin-1')
            except:
                df = pd.read_csv(self.data_path, encoding='cp1252')
        
        print(f"📈 Original data shape: {df.shape}")
        print(f"📅 Columns: {list(df.columns)}")
        
        # Filter for specified city
        if 'City' in df.columns:
            df_city = df[df['City'] == self.city].copy()
            print(f"🏙️ {self.city} data shape: {df_city.shape}")
        else:
            df_city = df.copy()
            print("⚠️ No City column found, using all data")
        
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
            print(f"🔍 Using column '{consumption_col}' as consumption data")
        
        # Downstream modules expect the target to be named 'consumption_kwh'
        df_city = df_city.rename(columns={consumption_col: 'consumption_kwh'})
        consumption_col = 'consumption_kwh'
        
        # Aggregate to hourly (sum consumption)
        print("⏰ Aggregating 3-minute data to hourly...")
        hourly_df = df_city.resample('h').agg({consumption_col: 'sum'})
        
        # Ensure continuous hourly index
        hourly_df = hourly_df.asfreq('h')
        
        print(f"📊 Hourly data shape: {hourly_df.shape}")
        return hourly_df, consumption_col
    
    def handle_missing_values(self, df, consumption_col):
        """Handle missing values with forward fill."""
        missing_count = df[consumption_col].isna().sum()
        print(f"❓ Missing values: {missing_count}")
        
        if missing_count > 0:
            # Forward fill
            df[consumption_col] = df[consumption_col].ffill()
            # If still missing (at start), backfill
            df[consumption_col] = df[consumption_col].bfill()
            print("✅ Missing values handled with forward fill")
        
        return df
    
    def cap_outliers(self, df, consumption_col, percentile=0.99):
        """Cap outliers at specified percentile."""
        upper_bound = df[consumption_col].quantile(percentile)
        outliers = (df[consumption_col] > upper_bound).sum()
        
        print(f"📊 Outliers (>{percentile*100}th percentile): {outliers}")
        df[consumption_col] = df[consumption_col].clip(upper=upper_bound)
        
        return df
    
    def fetch_weather(self, lat, lon, start_date, end_date):
        """Fetch weather data from Open-Meteo API."""
        try:
            print("🌤️ Fetching weather data from Open-Meteo...")
            url = "https://api.open-meteo.com/v1/forecast"
            params = {
                "latitude": lat,
                "longitude": lon,
                "hourly": ["temperature_2m", "relative_humidity_2m"],
                "start_date": start_date,
                "end_date": end_date,
                "timezone": "Asia/Kolkata"
            }
            
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            weather_df = pd.DataFrame({
                'timestamp': pd.to_datetime(data['hourly']['time']),
                'temperature': data['hourly']['temperature_2m'],
                'humidity': data['hourly']['relative_humidity_2m']
            })
            weather_df = weather_df.set_index('timestamp')
            
            print(f"✅ Weather data fetched: {weather_df.shape}")
            return weather_df
        
        except Exception as e:
            print(f"⚠️ Could not fetch weather data: {e}")
            return None
    
    def prepare_data(self, history_days=7, use_weather=False):
        """Complete data preparation pipeline."""
        # Load and aggregate
        df, consumption_col = self.load_and_aggregate()
        
        # Handle missing values and outliers
        df = self.handle_missing_values(df, consumption_col)
        df = self.cap_outliers(df, consumption_col)
        
        # Get last N days for training
        df = df.tail(history_days * 24 + 24)  # history + forecast window
        
        # Optionally add weather
        if use_weather:
            # Bareilly coordinates
            lat, lon = 28.367, 79.432
            start_date = df.index.min().strftime('%Y-%m-%d')
            end_date = (df.index.max() + timedelta(days=1)).strftime('%Y-%m-%d')
            
            weather_df = self.fetch_weather(lat, lon, start_date, end_date)
            if weather_df is not None:
                df = df.join(weather_df, how='left')
                df['temperature'] = df['temperature'].ffill()
                df['humidity'] = df['humidity'].ffill()
        
        print(f"✅ Final prepared data shape: {df.shape}")
        return df
