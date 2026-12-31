"""
Feature engineering module.
Creates temporal, lag, and rolling features for demand forecasting.
"""

import pandas as pd
import numpy as np

class FeatureEngineer:
    """Create features for time series forecasting."""
    
    def __init__(self):
        self.feature_columns = []
    
    def create_temporal_features(self, df):
        """Create temporal features with sin/cos encoding."""
        df = df.copy()
        
        # Hour of day (sin/cos encoding for cyclical pattern)
        df['hour'] = df.index.hour
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        # Day of week
        df['day_of_week'] = df.index.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        return df
    
    def create_lag_features(self, df, target_col='consumption_kwh'):
        """Create lag features."""
        df = df.copy()
        
        # Short-term lags
        df['lag_1'] = df[target_col].shift(1)
        df['lag_2'] = df[target_col].shift(2)
        df['lag_3'] = df[target_col].shift(3)
        
        # Daily seasonality
        df['lag_24'] = df[target_col].shift(24)
        
        return df
    
    def create_rolling_features(self, df, target_col='consumption_kwh'):
        """Create rolling statistics."""
        df = df.copy()
        
        # 24-hour rolling mean
        df['rolling_mean_24h'] = df[target_col].rolling(
            window=24, min_periods=1
        ).mean()
        
        return df
    
    def create_all_features(self, df, has_weather=False):
        """Create all features."""
        df = self.create_temporal_features(df)
        df = self.create_lag_features(df)
        df = self.create_rolling_features(df)
        
        # Define feature columns
        self.feature_columns = [
            'hour_sin', 'hour_cos', 'day_of_week', 'is_weekend',
            'lag_1', 'lag_2', 'lag_3', 'lag_24', 'rolling_mean_24h'
        ]
        
        if has_weather and 'temperature' in df.columns:
            self.feature_columns.extend(['temperature', 'humidity'])
        
        print(f"✅ Created {len(self.feature_columns)} features")
        return df
    
    def get_feature_columns(self):
        """Return list of feature column names."""
        return self.feature_columns
