# 24-Hour Electricity Demand Forecasting for Bareilly

Hourly electricity demand forecasting from 3-minute smart meter readings. A Ridge Regression model with time, lag and rolling features is compared with a seasonal naive baseline (same hour on the previous day).

The repo has two parts:

- A **notebook** run on real Kaggle smart meter data ([open in Colab](https://colab.research.google.com/github/adnanbasil10/electricity-forecast-bareilly/blob/master/Bareilly_Electricity_Demand_Forecast_Fast_Track.ipynb))
- A **command-line pipeline** that runs out of the box on a small synthetic dataset

![24-hour forecast on synthetic sample data](results/plots/forecast_overlay.png)

*Pipeline output on the synthetic sample data.*

## Results

Each result is a single 24-hour test window after 7 days of training. Read the evaluation notes below before quoting these numbers.

| Data | Model | MAE (kWh) | WAPE (%) | sMAPE (%) |
| --- | --- | --- | --- | --- |
| Kaggle smart meters, 31 Oct 2021 (notebook) | Seasonal naive | 0.91 | 15.73 | 16.17 |
| | **Ridge** | **0.65** | **11.28** | **11.43** |
| Synthetic `sample_data.csv` (`results/`) | Seasonal naive | 63.52 | 5.61 | 6.48 |
| | **Ridge** | **30.96** | **2.73** | **3.14** |

The two datasets have different scales, so their MAE values cannot be compared with each other.

### Evaluation notes

- **This is a one-step-ahead evaluation.** In the test window, the 1, 2 and 3-hour lags use actual values, and the 24-hour rolling mean includes the hour being predicted. A true day-ahead forecast would not have these values, so expect higher errors in that setting.
- The synthetic data is a sine-wave daily and weekly pattern plus random noise. Its results only show that the pipeline works.
- The last hour of the synthetic data is incomplete, which causes the large error at hour 24 for both models.

## Quick start

```bash
git clone https://github.com/adnanbasil10/electricity-forecast-bareilly.git
cd electricity-forecast-bareilly
pip install -r requirements.txt
python main.py --data_path sample_data.csv --output_dir output/
```

This writes `metrics.csv`, the forecast CSV, two plots, a PDF report and a ZIP of everything to `output/`.

To reproduce the files in `results/` exactly, use the single-file version:

```bash
python electricity_forecast_clean.py --data_path sample_data.csv --output_dir output/
```

The two scripts differ slightly. `main.py` caps outliers at the 99th percentile, which gives MAE 63.17 (naive) and 30.90 (Ridge) on the sample data. `electricity_forecast_clean.py` clips at the 0.5th and 99.5th percentiles and does not create a PDF.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--data_path` | required | Input CSV |
| `--output_dir` | `results` | Output folder |
| `--city` | `Bareilly` | Filter, used only if the CSV has a `City` column |
| `--history_days` | `7` | Days of training history |
| `--forecast_hours` | `24` | Keep at 24, the baseline and plots assume it |
| `--with_weather` | off | Add temperature and humidity from Open-Meteo (`main.py` only) |
| `--verbose` | off | More output |

`--with_weather` uses the Open-Meteo forecast API, which only serves recent dates. For older data the request fails and the run continues without weather.

## Data

Expected CSV format:

```csv
timestamp,City,consumption_kwh
2024-01-01 00:00:00,Bareilly,45.2
2024-01-01 00:03:00,Bareilly,44.8
```

If the names differ, the first column is used as the timestamp and the first numeric column as consumption.

- **Real data:** [Smart Meter Data: Mathura & Bareilly](https://www.kaggle.com/datasets/jehanbhathena/smart-meter-data-mathura-and-bareilly) on Kaggle. It is not included here. See the [dataset guide](docs/DATASET_GUIDE.md).
- **Synthetic data:** `sample_data.csv`, created by `generate_sample_data.py`. Running the script again overwrites the file with new dates.

## Method

1. Sum the 3-minute readings to hourly totals, fill gaps and limit outliers.
2. Build features: hour (sine and cosine), day of week, weekend flag, lags of 1, 2, 3 and 24 hours, and a 24-hour rolling mean.
3. Standardise the features and fit Ridge Regression (`alpha=1.0`) on the last 7 days.
4. Score the final 24 hours with MAE, WAPE and sMAPE.

## Repository layout

| Path | Purpose |
| --- | --- |
| `Bareilly_Electricity_Demand_Forecast_Fast_Track.ipynb` | Colab notebook with saved outputs |
| `main.py` | Pipeline entry point |
| `data_loader.py`, `features.py`, `models.py`, `evaluation.py`, `report_generator.py` | Pipeline modules |
| `electricity_forecast_clean.py` | Single-file version of the pipeline |
| `generate_sample_data.py`, `sample_data.csv` | Synthetic data |
| `enhanced_data_loading.py` | Alternative data-loading cell to paste into Colab (not a standalone script) |
| `results/` | Saved metrics, forecast and plots for the synthetic data |
| `docs/` | Colab, dataset and walkthrough guides |
