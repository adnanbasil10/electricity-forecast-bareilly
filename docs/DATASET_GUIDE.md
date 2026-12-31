# Complete Dataset Guide for Google Colab

## 📊 How to Download and Load the Kaggle Dataset in Google Colab

### Method 1: Direct Upload (Easiest)

#### Step 1: Download Dataset Locally
1. **Go to Kaggle**: https://www.kaggle.com/datasets/jehanbhathena/smart-meter-data-mathura-and-bareilly
2. **Click "Download"** button
3. **Extract the ZIP file** on your computer
4. **Find the CSV file** (usually named something like `smart_meter_data.csv`)

#### Step 2: Upload to Google Colab
1. **Open your notebook** in Google Colab
2. **Run the data upload cell** (it will show a file picker)
3. **Click "Choose Files"** and select your CSV file
4. **Wait for upload** to complete

```python
# This cell is already in your notebook
from google.colab import files
print("📤 Please upload the smart meter data CSV file...")
uploaded = files.upload()
uploaded_filename = list(uploaded.keys())[0]
print(f"✅ File uploaded: {uploaded_filename}")
```

---

### Method 2: Kaggle API (Professional)

#### Step 1: Get Kaggle API Credentials
1. **Go to Kaggle**: https://www.kaggle.com/account
2. **Click "Create New API Token"**
3. **Download `kaggle.json`** file
4. **Keep this file secure** (contains your API key)

#### Step 2: Upload API Key to Colab
```python
# Upload your kaggle.json file
from google.colab import files
files.upload()  # Upload kaggle.json
```

#### Step 3: Install Kaggle API and Download Dataset
```python
# Install kaggle
!pip install kaggle

# Move kaggle.json to the right location
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

# Download the dataset
!kaggle datasets download -d jehanbhathena/smart-meter-data-mathura-and-bareilly

# Extract the ZIP file
!unzip smart-meter-data-mathura-and-bareilly.zip

# List files to see what was downloaded
!ls -la
```

---

### Method 3: Direct URL Download (If Available)

```python
# If the dataset has a direct download link
import requests
import zipfile

# Download the dataset
url = "https://example.com/smart_meter_data.zip"  # Replace with actual URL
response = requests.get(url)

# Save and extract
with open("dataset.zip", "wb") as f:
    f.write(response.content)

with zipfile.ZipFile("dataset.zip", "r") as zip_ref:
    zip_ref.extractall(".")

print("Dataset downloaded and extracted!")
```

---

## 🔍 Understanding the Dataset Structure

### Expected CSV Format:
```csv
timestamp,City,consumption_kwh
2024-01-01 00:00:00,Bareilly,45.2
2024-01-01 00:03:00,Bareilly,44.8
2024-01-01 00:06:00,Bareilly,46.1
...
```

### Key Columns:
- **`timestamp`**: 3-minute intervals
- **`City`**: "Bareilly" or "Mathura"
- **`consumption_kwh`**: Electricity consumption in kWh

The Kaggle file used in the saved notebook run has different names: `x_Timestamp`, `t_kWh`, `z_Avg Voltage (Volt)`, `z_Avg Current (Amp)`, `y_Freq (Hz)` and `meter`. It has no `City` column. The notebook then uses the first column as the timestamp and the first numeric column (`t_kWh`) as consumption. The validation snippets below assume the names listed above, so rename the columns first.

---

## 🛠️ Data Loading and Validation

### Step 1: Load and Inspect Data
```python
# Load the CSV file
import pandas as pd
import numpy as np

# Load data
df = pd.read_csv(uploaded_filename)  # or your file name

# Display basic info
print(f"📈 Dataset shape: {df.shape}")
print(f"📅 Columns: {list(df.columns)}")
print(f"🏙️ Cities available: {df['City'].unique()}")
print(f"📊 Data types:")
print(df.dtypes)
```

### Step 2: Data Quality Check
```python
# Check for missing values
print("❓ Missing values:")
print(df.isnull().sum())

# Check data range
print(f"\n📅 Date range:")
print(f"From: {df['timestamp'].min()}")
print(f"To: {df['timestamp'].max()}")

# Check consumption statistics
print(f"\n📊 Consumption statistics:")
print(df['consumption_kwh'].describe())
```

### Step 3: Filter for Bareilly
```python
# Filter for Bareilly data
df_bareilly = df[df['City'] == 'Bareilly'].copy()
print(f"🏙️ Bareilly data shape: {df_bareilly.shape}")

# Convert timestamp to datetime
df_bareilly['timestamp'] = pd.to_datetime(df_bareilly['timestamp'])
df_bareilly = df_bareilly.sort_values('timestamp').reset_index(drop=True)

print(f"📅 Bareilly data range: {df_bareilly['timestamp'].min()} to {df_bareilly['timestamp'].max()}")
```

---

## 🔧 Troubleshooting Common Issues

### Issue 1: File Not Found
```python
# Check what files are available
import os
print("Available files:")
for file in os.listdir('.'):
    print(f"  - {file}")
```

### Issue 2: Wrong File Format
```python
# Try different encodings
try:
    df = pd.read_csv(uploaded_filename, encoding='utf-8')
except:
    try:
        df = pd.read_csv(uploaded_filename, encoding='latin-1')
    except:
        df = pd.read_csv(uploaded_filename, encoding='cp1252')
```

### Issue 3: Large File Size
```python
# For very large files, read in chunks
chunk_size = 10000
chunks = []
for chunk in pd.read_csv(uploaded_filename, chunksize=chunk_size):
    chunks.append(chunk)
    if len(chunks) * chunk_size > 100000:  # Limit to 100k rows for demo
        break

df = pd.concat(chunks, ignore_index=True)
print(f"📊 Loaded {len(df)} rows (limited for demo)")
```

---

## 📊 Data Preprocessing Pipeline

### Step 1: Handle Missing Values
```python
# Check missing values
missing_count = df_bareilly['consumption_kwh'].isna().sum()
print(f"Missing values: {missing_count}")

if missing_count > 0:
    # Forward fill, then backfill
    df_bareilly['consumption_kwh'] = df_bareilly['consumption_kwh'].ffill()
    df_bareilly['consumption_kwh'] = df_bareilly['consumption_kwh'].bfill()
    print("✅ Missing values handled")
```

### Step 2: Handle Outliers
```python
# Cap outliers at 0.5th and 99.5th percentiles
lower_bound = df_bareilly['consumption_kwh'].quantile(0.005)
upper_bound = df_bareilly['consumption_kwh'].quantile(0.995)

outliers = ((df_bareilly['consumption_kwh'] < lower_bound) | 
            (df_bareilly['consumption_kwh'] > upper_bound)).sum()

df_bareilly['consumption_kwh'] = df_bareilly['consumption_kwh'].clip(
    lower=lower_bound, upper=upper_bound
)

print(f"📊 Clipped {outliers} outliers")
```

### Step 3: Resample to Hourly
```python
# Set timestamp as index
df_bareilly = df_bareilly.set_index('timestamp')

# Resample to hourly (sum consumption)
hourly_df = df_bareilly.resample('h').agg({'consumption_kwh': 'sum'})
hourly_df = hourly_df.asfreq('h')

print(f"⏰ Hourly data shape: {hourly_df.shape}")
print(f"📅 Hourly range: {hourly_df.index.min()} to {hourly_df.index.max()}")
```

---

## 🎯 Complete Data Loading Cell for Colab

Here's a complete cell you can add to your notebook:

```python
# Complete Data Loading and Preprocessing Cell
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(uploaded_filename):
    """Complete data loading and preprocessing pipeline."""
    
    print("📊 Loading and preprocessing data...")
    
    # Load CSV data
    try:
        df = pd.read_csv(uploaded_filename)
    except:
        # Try different encodings
        try:
            df = pd.read_csv(uploaded_filename, encoding='latin-1')
        except:
            df = pd.read_csv(uploaded_filename, encoding='cp1252')
    
    print(f"📈 Original data shape: {df.shape}")
    print(f"📅 Columns: {list(df.columns)}")
    print(f"🏙️ Cities available: {df['City'].unique() if 'City' in df.columns else 'No City column'}")
    
    # Filter for Bareilly
    if 'City' in df.columns:
        df_bareilly = df[df['City'] == 'Bareilly'].copy()
        print(f"🏙️ Bareilly data shape: {df_bareilly.shape}")
    else:
        df_bareilly = df.copy()
        print("⚠️ No City column found, using all data")
    
    # Convert timestamp to datetime
    timestamp_col = 'timestamp' if 'timestamp' in df_bareilly.columns else df_bareilly.columns[0]
    df_bareilly[timestamp_col] = pd.to_datetime(df_bareilly[timestamp_col])
    df_bareilly = df_bareilly.sort_values(timestamp_col).reset_index(drop=True)
    
    # Set timestamp as index
    df_bareilly = df_bareilly.set_index(timestamp_col)
    
    # Identify consumption column
    consumption_col = 'consumption_kwh' if 'consumption_kwh' in df_bareilly.columns else 'consumption'
    if consumption_col not in df_bareilly.columns:
        numeric_cols = df_bareilly.select_dtypes(include=[np.number]).columns
        consumption_col = numeric_cols[0] if len(numeric_cols) > 0 else df_bareilly.columns[0]
        print(f"🔍 Using column '{consumption_col}' as consumption data")
    
    # Resample to hourly (sum consumption)
    hourly_df = df_bareilly.resample('h').agg({consumption_col: 'sum'})
    hourly_df = hourly_df.asfreq('h')
    
    print(f"📊 Hourly data shape: {hourly_df.shape}")
    print(f"📅 Hourly data range: {hourly_df.index.min()} to {hourly_df.index.max()}")
    
    # Handle missing values
    missing_count = hourly_df[consumption_col].isna().sum()
    if missing_count > 0:
        hourly_df[consumption_col] = hourly_df[consumption_col].ffill()
        hourly_df[consumption_col] = hourly_df[consumption_col].bfill()
        print(f"✅ Filled {missing_count} missing values")
    
    # Cap outliers
    lower_bound = hourly_df[consumption_col].quantile(0.005)
    upper_bound = hourly_df[consumption_col].quantile(0.995)
    outliers = ((hourly_df[consumption_col] < lower_bound) | 
                (hourly_df[consumption_col] > upper_bound)).sum()
    
    hourly_df[consumption_col] = hourly_df[consumption_col].clip(
        lower=lower_bound, upper=upper_bound
    )
    
    print(f"📊 Clipped {outliers} outliers")
    print(f"✅ Data preprocessing complete!")
    
    return hourly_df, consumption_col

# Use the function
hourly_df, consumption_col = load_and_preprocess_data(uploaded_filename)
```

---

## 🚀 Quick Start for Colab

### If you want to get started immediately:

1. **Open your notebook** in Google Colab
2. **Run the first cell** (environment setup)
3. **In the data upload cell**, click "Choose Files"
4. **Upload your CSV file** (or skip to use synthetic data)
5. **Run all remaining cells** (Ctrl+Shift+A)
6. **Get your results** in 5-10 minutes!

### The notebook will automatically:
- ✅ Handle data loading and preprocessing
- ✅ Create synthetic data if no file uploaded
- ✅ Train models and generate forecasts
- ✅ Create visualizations and reports
- ✅ Export all results as ZIP file

---

**🎯 You're all set! The notebook is designed to work seamlessly with any electricity consumption dataset, and it will automatically handle data preprocessing, model training, and result generation.**
