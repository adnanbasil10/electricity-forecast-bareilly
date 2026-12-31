#!/usr/bin/env python3
"""
Generate sample data for testing the electricity demand forecasting system.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data():
    """Generate realistic sample electricity consumption data."""
    print("Generating sample electricity consumption data...")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate 10 days of 3-minute interval data
    start_date = datetime.now() - timedelta(days=10)
    timestamps = pd.date_range(start=start_date, periods=10*24*20, freq='3min')
    
    # Create realistic consumption patterns
    base_consumption = 50  # Base consumption
    daily_pattern = 20 * np.sin(2 * np.pi * np.arange(len(timestamps)) / (24*20))  # Daily cycle
    weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(len(timestamps)) / (7*24*20))  # Weekly cycle
    noise = np.random.normal(0, 5, len(timestamps))
    
    consumption = base_consumption + daily_pattern + weekly_pattern + noise
    consumption = np.maximum(consumption, 0)  # Ensure non-negative
    
    # Create sample dataset
    sample_data = pd.DataFrame({
        'timestamp': timestamps,
        'City': 'Bareilly',
        'consumption_kwh': consumption
    })
    
    # Save to CSV
    sample_data.to_csv('sample_data.csv', index=False)
    print(f"Sample data generated: sample_data.csv")
    print(f"Data shape: {sample_data.shape}")
    print(f"Date range: {sample_data['timestamp'].min()} to {sample_data['timestamp'].max()}")
    
    return sample_data

if __name__ == "__main__":
    generate_sample_data()
