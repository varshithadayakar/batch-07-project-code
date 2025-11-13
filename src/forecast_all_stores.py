import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import warnings

warnings.filterwarnings("ignore")

# ======================================
# STEP 1: Load and clean the dataset
# ======================================
data = pd.read_csv("Data/train.csv", parse_dates=['Date'])
print("✅ Data loaded successfully!")

data = data.sort_values(['Store', 'Date'])
data = data.fillna(0)

# Containers for metrics and forecasts
results_list = []
future_forecasts = []

# Unique stores
stores = data['Store'].unique()
print(f"📊 Total Stores found: {len(stores)}")

# ======================================
# STEP 2: Run SARIMA for each store
# ======================================
for store_id in stores:
    store_data = data[data['Store'] == store_id]
    store_data = store_data.set_index('Date').asfreq('D')
    store_data['Sales'] = store_data['Sales'].fillna(method='ffill')
    
    # Split data (last 90 days for testing)
    train = store_data.iloc[:-90]
    test = store_data.iloc[-90:]
    
    try:
        # Build SARIMA model
        model = SARIMAX(train['Sales'], order=(1,1,1), seasonal_order=(1,1,1,7))
        model_fit = model.fit(disp=False)
        
        # Forecast for test period
        forecast = model_fit.forecast(steps=len(test))
        
        # Evaluation metrics
        mae = mean_absolute_error(test['Sales'], forecast)
        rmse = np.sqrt(mean_squared_error(test['Sales'], forecast))
        
        results_list.append({
            'Store': store_id,
            'MAE': mae,
            'RMSE': rmse
        })
        
        print(f"✅ Store {store_id} done | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

        # ======================================
        # STEP 3: Predict next 30 days
        # ======================================
        future_forecast = model_fit.forecast(steps=30)
        future_dates = pd.date_range(start=store_data.index[-1] + pd.Timedelta(days=1), periods=30, freq='D')

        future_df = pd.DataFrame({
            'Store': store_id,
            'Date': future_dates,
            'Predicted_Sales': future_forecast
        })
        future_forecasts.append(future_df)

    except Exception as e:
        print(f"❌ Store {store_id} failed: {e}")

# ======================================
# STEP 4: Save results
# ======================================
results_df = pd.DataFrame(results_list)
results_df.to_csv("store_forecast_results.csv", index=False)

future_forecast_df = pd.concat(future_forecasts, ignore_index=True)
future_forecast_df.to_csv("future_sales_forecast_30days.csv", index=False)

print("\n📁 Files saved:")
print("   - store_forecast_results.csv (MAE/RMSE for each store)")
print("   - future_sales_forecast_30days.csv (next 30 days prediction)")

# Summary
print("\n📊 Performance Summary:")
print(results_df.describe())
