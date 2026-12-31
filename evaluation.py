"""
Evaluation metrics and visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class Evaluator:
    """Compute metrics and generate plots."""
    
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def compute_metrics(self, y_true, y_pred):
        """Compute MAE, WAPE, and sMAPE."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # MAE
        mae = np.mean(np.abs(y_true - y_pred))
        
        # WAPE (Weighted Absolute Percentage Error)
        wape = np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)) * 100
        
        # sMAPE (Symmetric Mean Absolute Percentage Error)
        smape = np.mean(
            200 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))
        )
        
        return {
            'MAE': round(mae, 2),
            'WAPE': round(wape, 2),
            'sMAPE': round(smape, 2)
        }
    
    def horizon_wise_mae(self, y_true, y_pred):
        """Calculate MAE for each forecast horizon."""
        horizon_mae = []
        for h in range(len(y_true)):
            mae_h = np.abs(y_true[h] - y_pred[h])
            horizon_mae.append(mae_h)
        return horizon_mae
    
    def plot_forecast_overlay(self, historical_df, forecast_timestamps, 
                              forecast_values, baseline_values, save_path):
        """Plot last 3 days of actuals with 24-hour forecast overlay."""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Plot last 3 days of historical data
        last_3_days = historical_df.tail(72)
        ax.plot(last_3_days.index, last_3_days['consumption_kwh'],
                label='Historical', color='blue', linewidth=2)
        
        # Plot Ridge forecast
        ax.plot(forecast_timestamps, forecast_values,
                label='Ridge Forecast', color='red', linestyle='--', 
                linewidth=2, marker='o', markersize=4)
        
        # Plot baseline
        ax.plot(forecast_timestamps, baseline_values,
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
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 Forecast overlay plot saved: {save_path}")
    
    def plot_horizon_mae(self, horizon_mae_baseline, horizon_mae_ridge, save_path):
        """Plot horizon-wise MAE comparison."""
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
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📊 Horizon MAE plot saved: {save_path}")
