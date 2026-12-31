#!/usr/bin/env python3
"""
24-Hour Electricity Demand Forecasting for Bareilly
Main CLI application for electricity demand forecasting.

Usage:
    python main.py --data_path data.csv --output_dir results/
    python main.py --help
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

# Import our modules
from data_loader import DataLoader
from features import FeatureEngineer
from models import SeasonalNaiveModel, RidgeModel
from evaluation import Evaluator
from report_generator import ReportGenerator

# Status messages use emoji, which the default Windows console encoding cannot print
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

def create_directories(output_dir):
    """Create necessary output directories."""
    os.makedirs(f'{output_dir}/plots', exist_ok=True)
    os.makedirs(f'{output_dir}/data', exist_ok=True)
    print(f"Created output directories in {output_dir}")

def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='24-Hour Electricity Demand Forecasting for Bareilly',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --data_path data.csv --output_dir results/
  python main.py --data_path data.csv --with_weather --output_dir results/
  python main.py --help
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
        print(f"❌ Error: Data file not found: {args.data_path}")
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
        print("\n[1/7] Loading and preprocessing data...")
        loader = DataLoader(args.data_path, args.city)
        df = loader.prepare_data(history_days=args.history_days, use_weather=args.with_weather)
        
        if args.verbose:
            print(f"📊 Data shape: {df.shape}")
            print(f"📅 Date range: {df.index.min()} to {df.index.max()}")
        
        # Step 2: Feature engineering
        print("\n[2/7] Creating features...")
        engineer = FeatureEngineer()
        df = engineer.create_all_features(df, has_weather=args.with_weather)
        feature_cols = engineer.get_feature_columns()
        
        if args.verbose:
            print(f"🔧 Created {len(feature_cols)} features")
        
        # Step 3: Split data
        print("\n[3/7] Splitting data for training and forecasting...")
        total_hours = args.history_days * 24 + args.forecast_hours
        df_recent = df.tail(total_hours).copy()
        
        train_df = df_recent.iloc[:-args.forecast_hours].copy()
        forecast_df = df_recent.iloc[-args.forecast_hours:].copy()
        
        if args.verbose:
            print(f"📈 Training data: {train_df.shape}")
            print(f"🔮 Forecast data: {forecast_df.shape}")
        
        # Step 4: Train models
        print("\n[4/7] Training forecasting models...")
        
        # Baseline model
        baseline_model = SeasonalNaiveModel()
        baseline_forecast = baseline_model.forecast(train_df, horizon=args.forecast_hours)
        
        # Ridge model
        ridge_model = RidgeModel(alpha=1.0)
        ridge_model.train(train_df, feature_cols)
        ridge_forecast = ridge_model.forecast(forecast_df, feature_cols)
        
        # Get actual values
        y_actual = forecast_df['consumption_kwh'].values
        
        if args.verbose:
            print(f"✅ Models trained successfully")
            print(f"📊 Ridge forecast shape: {ridge_forecast.shape}")
        
        # Step 5: Evaluation
        print("\n[5/7] Evaluating models...")
        evaluator = Evaluator()
        
        baseline_metrics = evaluator.compute_metrics(y_actual, baseline_forecast)
        ridge_metrics = evaluator.compute_metrics(y_actual, ridge_forecast)
        
        print(f"📈 Baseline MAE: {baseline_metrics['MAE']} kWh")
        print(f"📈 Ridge MAE: {ridge_metrics['MAE']} kWh")
        
        improvement = ((baseline_metrics['MAE'] - ridge_metrics['MAE']) / baseline_metrics['MAE']) * 100
        print(f"🎯 Ridge improvement: {improvement:.1f}% over baseline")
        
        # Save metrics
        metrics_df = pd.DataFrame({
            'Model': ['Seasonal Naive', 'Ridge Regression'],
            'MAE': [baseline_metrics['MAE'], ridge_metrics['MAE']],
            'WAPE': [baseline_metrics['WAPE'], ridge_metrics['WAPE']],
            'sMAPE': [baseline_metrics['sMAPE'], ridge_metrics['sMAPE']]
        })
        metrics_path = f'{args.output_dir}/data/metrics.csv'
        metrics_df.to_csv(metrics_path, index=False)
        print(f"💾 Metrics saved: {metrics_path}")
        
        # Step 6: Generate visualizations
        print("\n[6/7] Creating visualizations...")
        
        # Forecast overlay plot
        evaluator.plot_forecast_overlay(
            train_df,
            forecast_df.index,
            ridge_forecast,
            baseline_forecast,
            f'{args.output_dir}/plots/forecast_overlay.png'
        )
        
        # Horizon-wise MAE plot
        horizon_mae_baseline = evaluator.horizon_wise_mae(y_actual, baseline_forecast)
        horizon_mae_ridge = evaluator.horizon_wise_mae(y_actual, ridge_forecast)
        
        evaluator.plot_horizon_mae(
            horizon_mae_baseline,
            horizon_mae_ridge,
            f'{args.output_dir}/plots/horizon_mae.png'
        )
        
        # Step 7: Save forecast and generate report
        print("\n[7/7] Saving results and generating report...")
        
        # Save forecast
        forecast_output = pd.DataFrame({
            'timestamp': forecast_df.index,
            'yhat': ridge_forecast,
            'y_actual': y_actual,
            'baseline_forecast': baseline_forecast
        })
        forecast_path = f'{args.output_dir}/data/forecast_T_plus_24.csv'
        forecast_output.to_csv(forecast_path, index=False)
        print(f"💾 Forecast saved: {forecast_path}")
        
        # Generate report
        report_gen = ReportGenerator()
        report_path = f'{args.output_dir}/forecast_report.pdf'
        report_gen.generate_report(
            baseline_metrics, ridge_metrics, 
            f'{args.output_dir}/plots/forecast_overlay.png',
            f'{args.output_dir}/plots/horizon_mae.png',
            report_path
        )
        print(f"📄 Report generated: {report_path}")
        
        # Create ZIP file
        zip_path = f'{args.output_dir}/forecast_results.zip'
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(args.output_dir):
                for file in files:
                    if not file.endswith('.zip'):
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, args.output_dir)
                        zipf.write(file_path, arcname)
        
        print(f"📦 ZIP file created: {zip_path}")
        
        print("\n" + "=" * 80)
        print("FORECASTING COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print(f"📊 Results saved in: {args.output_dir}")
        print(f"📦 ZIP file: {zip_path}")
        print(f"📄 Report: {report_path}")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
