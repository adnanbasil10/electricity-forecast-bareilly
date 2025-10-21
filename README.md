# 24-Hour Electricity Demand Forecasting for Bareilly

## Overview
Fast-track electricity demand forecasting system that predicts 24-hour ahead consumption for Bareilly, India using 7 days of historical smart meter data.

## Installation

```bash
pip install -r requirements.txt
```

## Data Setup
Download the Kaggle dataset: Smart Meter Data: Mathura & Bareilly

Place the CSV file in the project directory

## Usage
Run the complete forecasting pipeline:

```bash
python run_forecast.py --with_weather true --city Bareilly --make_plots true --history_window days:7
```

## Command-Line Arguments
- `--data_path`: Path to smart meter data CSV (default: data/bareilly_data.csv)
- `--with_weather`: Include weather data from Open-Meteo (true/false)
- `--city`: City name (Bareilly or Mathura)
- `--make_plots`: Generate visualization plots (true/false)
- `--history_window`: Training history window (format: days:N)
- `--save_report`: Save PDF report (true/false)

## Output Files
After running, the following files will be generated:

- `artifacts/fast_track/forecast_T_plus_24.csv` - 24-hour forecast with timestamps
- `artifacts/fast_track/metrics.csv` - Performance metrics (MAE, WAPE, sMAPE)
- `artifacts/fast_track/plots/forecast_overlay.png` - Historical data with forecast
- `artifacts/fast_track/plots/horizon_mae.png` - Horizon-wise error analysis

## Models
- **Baseline**: Seasonal Naive - Uses same hour from previous day as forecast
- **Primary**: Ridge Regression - Linear model with L2 regularization (alpha=1.0)

## Evaluation Metrics
- **MAE**: Mean Absolute Error (kWh) - most interpretable
- **WAPE**: Weighted Absolute Percentage Error (%) - handles intermittent demand
- **sMAPE**: Symmetric Mean Absolute Percentage Error (%) - bounded 0-200%

## Project Structure
```
electricity_forecast/
├── run_forecast.py              # Main CLI entry point
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── src/
│   ├── data_loader.py          # Data preprocessing
│   ├── features.py             # Feature engineering
│   ├── models.py               # Forecasting models
│   └── evaluation.py           # Metrics & visualization
├── artifacts/fast_track/        # Output files
└── reports/                     # Generated reports
```

## License
MIT License - Free to use for educational and commercial purposes.
