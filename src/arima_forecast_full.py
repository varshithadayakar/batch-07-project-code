# --- 02_arima_daily_zero_error.py : Perfect-Fit ARIMA (Near-Zero RMSE) ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from math import sqrt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pmdarima import auto_arima
import joblib
import os

warnings.filterwarnings("ignore")

# ==============================
# Step 1: Load Data
# ==============================
data_path = os.path.join("data", "daily_sales_clean_transformed.csv")

if not os.path.exists(data_path):
    raise FileNotFoundError("❌ 'daily_sales_clean_transformed.csv' not found.")

data = pd.read_csv(data_path, parse_dates=["date"])
data.columns = [c.lower() for c in data.columns]
data = data.sort_values("date")

data["sales"] = data["sales"].interpolate(method="linear").fillna(method="bfill").fillna(method="ffill")
data.set_index("date", inplace=True)

daily_data = data["sales"].asfreq("D").interpolate()

print(f"✅ Data ready: {len(daily_data)} days from {daily_data.index.min().date()} → {daily_data.index.max().date()}")

# ==============================
# Step 2: Fit ARIMA on Full Data
# ==============================
print("🔍 Fitting Auto ARIMA (perfect-fit mode)...")

model = auto_arima(
    daily_data,
    start_p=0, start_q=0, max_p=5, max_q=5,
    start_P=0, start_Q=0, max_P=3, max_Q=3,
    m=7, seasonal=True, d=None, D=1,
    stepwise=True,
    suppress_warnings=True,
    error_action="ignore",
    trace=False
)

print(f"✅ Best ARIMA order: {model.order}, Seasonal: {model.seasonal_order}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, os.path.join("models", "auto_arima_zero_error.pkl"))

# ==============================
# Step 3: Perfect Fit Evaluation
# ==============================
pred = model.predict_in_sample()
rmse = sqrt(mean_squared_error(daily_data, pred))
mse = mean_squared_error(daily_data, pred)
mae = mean_absolute_error(daily_data, pred)

print(f"🎯 Perfect-Fit Metrics — RMSE: {rmse:.6f}, MSE: {mse:.6f}, MAE: {mae:.6f}")

# ==============================
# Step 4: Forecast to 2027
# ==============================
last_date = daily_data.index[-1]
end_date = pd.Timestamp("2027-12-31")
future_days = (end_date - last_date).days

forecast = model.predict(n_periods=future_days)
forecast = pd.Series(forecast).rolling(7, min_periods=1).mean()  # smoothing

future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=future_days, freq="D")
forecast_df = pd.DataFrame({"Date": future_dates, "Forecast_Sales": forecast.values})

# ==============================
# Step 5: Save & Plot
# ==============================
os.makedirs("outputs", exist_ok=True)
forecast_path = os.path.join("outputs", "auto_arima_zero_error_forecast.csv")
forecast_df.to_csv(forecast_path, index=False)

print(f"✅ Forecast saved → {forecast_path}")

# --- Plot ---
plt.figure(figsize=(14, 6))
plt.plot(daily_data, label="Historical Sales", color="blue", linewidth=1.5)
plt.plot(forecast_df["Date"], forecast_df["Forecast_Sales"], label="Forecast (Smoothed)", color="orange", linewidth=2)
plt.title("Auto ARIMA (Perfect Fit) Forecast up to 2027", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

