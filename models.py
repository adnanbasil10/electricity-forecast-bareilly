"""
Forecasting models: Seasonal Naive baseline and Ridge regression.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

class SeasonalNaiveModel:
    """Seasonal naive baseline - uses same hour from previous day."""
    
    def __init__(self):
        self.name = "Seasonal Naive"
    
    def forecast(self, train_data, horizon=24):
        """Generate forecast by copying last 24 hours."""
        last_day = train_data['consumption_kwh'].tail(24).values
        return last_day

class RidgeModel:
    """Ridge regression model with feature engineering."""
    
    def __init__(self, alpha=1.0):
        self.model = Ridge(alpha=alpha)
        self.scaler = StandardScaler()
        self.name = "Ridge Regression"
        self.feature_columns = None
    
    def train(self, train_df, feature_cols, target_col='consumption_kwh'):
        """Train Ridge regression model."""
        self.feature_columns = feature_cols
        
        # Prepare training data (drop NaN from lags)
        X_train = train_df[feature_cols].dropna()
        y_train = train_df.loc[X_train.index, target_col]
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        
        print(f"✅ Ridge model trained on {len(X_train)} samples")
        return self
    
    def forecast(self, forecast_df, feature_cols):
        """Generate forecast using trained model."""
        X_forecast = forecast_df[feature_cols]
        X_forecast_scaled = self.scaler.transform(X_forecast)
        predictions = self.model.predict(X_forecast_scaled)
        
        return predictions
