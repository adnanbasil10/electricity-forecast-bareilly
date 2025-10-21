# Enhanced Data Loading Cell for Google Colab
# Replace the data upload cell in your notebook with this enhanced version

# Upload data file
from google.colab import files

print("📤 Please upload the smart meter data CSV file...")
print("💡 If you don't have the dataset, the notebook will create synthetic data automatically")
uploaded = files.upload()

# Get the uploaded filename
if uploaded:
    uploaded_filename = list(uploaded.keys())[0]
    print(f"✅ File uploaded: {uploaded_filename}")
    
    # Enhanced data loading and preprocessing
    print("\n📊 Loading and preprocessing data...")
    
    # Load CSV data with error handling
    try:
        df = pd.read_csv(uploaded_filename)
        print(f"📈 Original data shape: {df.shape}")
        print(f"📅 Columns: {list(df.columns)}")
        
        # Check if City column exists
        if 'City' in df.columns:
            print(f"🏙️ Cities available: {df['City'].unique()}")
            
            # Filter for Bareilly
            df_bareilly = df[df['City'] == 'Bareilly'].copy()
            print(f"🏙️ Bareilly data shape: {df_bareilly.shape}")
            
            if len(df_bareilly) == 0:
                print("⚠️ No Bareilly data found, using all data")
                df_bareilly = df.copy()
        else:
            print("⚠️ No City column found, using all data")
            df_bareilly = df.copy()
        
        # Convert timestamp to datetime
        timestamp_col = 'timestamp' if 'timestamp' in df_bareilly.columns else df_bareilly.columns[0]
        df_bareilly[timestamp_col] = pd.to_datetime(df_bareilly[timestamp_col])
        df_bareilly = df_bareilly.sort_values(timestamp_col).reset_index(drop=True)
        
        print(f"📅 Data range: {df_bareilly[timestamp_col].min()} to {df_bareilly[timestamp_col].max()}")
        print(f"📊 Sample data:")
        print(df_bareilly.head())
        
        # Check for missing values
        print(f"\n❓ Missing values:")
        print(df_bareilly.isnull().sum())
        
        # Set timestamp as index
        df_bareilly = df_bareilly.set_index(timestamp_col)
        
        # Identify consumption column
        consumption_col = 'consumption_kwh' if 'consumption_kwh' in df_bareilly.columns else 'consumption'
        if consumption_col not in df_bareilly.columns:
            # Find numeric column that looks like consumption
            numeric_cols = df_bareilly.select_dtypes(include=[np.number]).columns
            consumption_col = numeric_cols[0] if len(numeric_cols) > 0 else df_bareilly.columns[0]
            print(f"🔍 Using column '{consumption_col}' as consumption data")
        
        print(f"✅ Data loaded successfully!")
        print(f"📊 Ready for preprocessing with {len(df_bareilly)} records")
        
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        print("🔄 Falling back to synthetic data...")
        uploaded_filename = None

else:
    print("⚠️ No file uploaded, will create synthetic data")
    uploaded_filename = None

# If no file uploaded, create synthetic data for demonstration
if not uploaded_filename:
    print("🔄 Creating synthetic data for demonstration...")
    
    # Create synthetic data with realistic patterns
    np.random.seed(42)
    start_date = datetime.now() - timedelta(days=10)
    timestamps = pd.date_range(start=start_date, periods=10*24*20, freq='3min')  # 10 days, 3-min intervals
    
    # Create realistic consumption patterns
    base_consumption = 50  # Base consumption
    daily_pattern = 20 * np.sin(2 * np.pi * np.arange(len(timestamps)) / (24*20))  # Daily cycle
    weekly_pattern = 10 * np.sin(2 * np.pi * np.arange(len(timestamps)) / (7*24*20))  # Weekly cycle
    noise = np.random.normal(0, 5, len(timestamps))
    
    consumption = base_consumption + daily_pattern + weekly_pattern + noise
    consumption = np.maximum(consumption, 0)  # Ensure non-negative
    
    # Create synthetic dataset
    synthetic_data = pd.DataFrame({
        'timestamp': timestamps,
        'City': 'Bareilly',
        'consumption_kwh': consumption
    })
    
    synthetic_data.to_csv('synthetic_bareilly_data.csv', index=False)
    uploaded_filename = 'synthetic_bareilly_data.csv'
    print(f"✅ Synthetic data created: {uploaded_filename}")
    print(f"📊 Synthetic data shape: {synthetic_data.shape}")
    print(f"📅 Synthetic data range: {synthetic_data['timestamp'].min()} to {synthetic_data['timestamp'].max()}")
