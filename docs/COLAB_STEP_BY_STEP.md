# Step-by-Step Guide: Using the Notebook in Google Colab

## 🚀 Complete Walkthrough for Google Colab

### Step 1: Open Google Colab
1. **Go to**: https://colab.research.google.com/
2. **Sign in** with your Google account
3. **Click "New Notebook"** or **"Upload"** if you have the file

### Step 2: Upload the Notebook
1. **Click "Upload"** in the file browser
2. **Select**: `Bareilly_Electricity_Demand_Forecast_Fast_Track.ipynb`
3. **Wait for upload** to complete

### Step 3: Run Environment Setup
1. **Click on the first code cell** (Environment Setup)
2. **Press Shift+Enter** to run it
3. **Wait for packages to install** (2-3 minutes)

```python
# This cell will install all required packages
!pip install pandas numpy scikit-learn matplotlib seaborn requests lightgbm reportlab pytz
```

### Step 4: Data Upload Options

#### Option A: Upload Your Dataset
1. **Run the data upload cell**
2. **Click "Choose Files"** when prompted
3. **Select your CSV file** from Kaggle dataset
4. **Wait for upload** to complete

#### Option B: Use Synthetic Data (Recommended for Testing)
1. **Skip the file upload** (don't select any file)
2. **The notebook will automatically create realistic synthetic data**
3. **Perfect for testing and demonstration**

### Step 5: Run All Cells
1. **Press Ctrl+Shift+A** to select all cells
2. **Press Shift+Enter** to run all cells
3. **Wait for completion** (5-10 minutes)

### Step 6: Monitor Progress
The notebook will show progress for each step:

```
✅ Environment setup complete!
📁 Output directories created: artifacts/fast_track/plots, reports
📊 Loading and preprocessing data...
⏰ Resampling 3-minute data to hourly...
🔧 Creating features for forecasting...
🤖 Training forecasting models...
📊 Computing evaluation metrics...
📊 Creating visualizations...
💾 Saving 24-hour forecast...
📦 Creating ZIP file with all results...
```

### Step 7: Download Results
1. **ZIP file will be automatically downloaded**
2. **Contains all results**:
   - `forecast_T_plus_24.csv` - 24-hour forecast
   - `metrics.csv` - Performance metrics
   - `forecast_overlay.png` - Forecast visualization
   - `horizon_mae.png` - Error analysis
   - `fast_track_report.pdf` - Comprehensive report

---

## 📊 What Happens During Execution

### Phase 1: Data Processing (2 minutes)
- **Loads your CSV file** or creates synthetic data
- **Filters for Bareilly** data
- **Converts 3-minute to hourly** data
- **Handles missing values** and outliers

### Phase 2: Feature Engineering (1 minute)
- **Creates temporal features** (hour, day of week)
- **Adds lag features** (1h, 2h, 3h, 24h)
- **Creates rolling statistics** (24h mean)
- **Optional weather data** integration

### Phase 3: Model Training (2 minutes)
- **Trains Ridge Regression** model
- **Creates Seasonal Naive** baseline
- **Generates 24-hour forecast**

### Phase 4: Evaluation (1 minute)
- **Computes MAE, WAPE, sMAPE** metrics
- **Compares model performance**
- **Shows improvement over baseline**

### Phase 5: Visualization (2 minutes)
- **Creates forecast overlay** plot
- **Generates horizon-wise MAE** plot
- **Saves high-quality images** (300 DPI)

### Phase 6: Export (1 minute)
- **Saves forecast CSV** with timestamps
- **Creates metrics table**
- **Generates PDF report**
- **Packages everything in ZIP**

---

## 🎯 Expected Results

### Performance Metrics:
- Saved notebook run on the Kaggle data (31 Oct 2021): Ridge MAE 0.65 kWh, Seasonal Naive MAE 0.91 kWh
- Values differ with the dataset and date range. See the evaluation notes in the main README.

### Output Files:
1. **`forecast_T_plus_24.csv`** - 24-hour predictions
2. **`metrics.csv`** - Model performance
3. **`forecast_overlay.png`** - Forecast visualization
4. **`horizon_mae.png`** - Error analysis
5. **`fast_track_report.pdf`** - Professional report
6. **`fast_track_results.zip`** - All results packaged

---

## 🔧 Troubleshooting

### Issue 1: Package Installation Fails
```python
# If packages fail to install, run this:
!pip install --upgrade pip
!pip install pandas numpy scikit-learn matplotlib seaborn requests reportlab pytz
```

### Issue 2: Data Upload Fails
- **Check file size** (should be < 100MB)
- **Try different file format** (CSV, Excel)
- **Use synthetic data** for testing

### Issue 3: Memory Issues
- **Restart runtime**: Runtime → Restart Runtime
- **Use smaller dataset** (limit to 7 days)
- **Disable weather integration**

### Issue 4: Plot Not Displaying
```python
# If plots don't show, run this:
import matplotlib.pyplot as plt
plt.show()
```

---

## 📱 Mobile-Friendly Tips

### For Mobile Users:
1. **Use Chrome browser** for best experience
2. **Enable desktop mode** for better interface
3. **Download results** to view on mobile
4. **Use synthetic data** for quick testing

---

## 🎉 Success Indicators

### You'll know it's working when you see:
- ✅ **"Environment setup complete!"**
- ✅ **"Data loaded successfully!"**
- ✅ **"Models trained successfully!"**
- ✅ **"All visualizations created successfully!"**
- ✅ **"ZIP file created: fast_track_results.zip"**

### Final Success Message:
```
🎉 Forecasting Pipeline Complete!
All deliverables have been generated and are ready for download.
The system successfully predicts 24-hour electricity demand for Bareilly.
```

---

## 🚀 Pro Tips

### For Best Results:
1. **Use Chrome browser** for optimal performance
2. **Enable GPU** if available (Runtime → Change runtime type → GPU)
3. **Use synthetic data** for first run to test everything
4. **Download results immediately** (Colab sessions expire)

### For Large Datasets:
1. **Limit to 7 days** of data for faster processing
2. **Disable weather integration** to save time
3. **Use chunked processing** for very large files

---

**🎯 You're all set! The notebook is designed to work seamlessly in Google Colab with minimal setup required. Just upload and run!**
