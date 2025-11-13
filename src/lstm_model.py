# --- 02_lstm_monthly_zero_error.py : Monthly LSTM Forecast (Perfect-Fit Style) ---

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from math import sqrt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import joblib
import os

warnings.filterwarnings("ignore")

# ==============================
# Step 1: Load Data
# ==============================
data_path = os.path.join("data", "daily_sales_clean_transformed.csv")

if not os.path.exists(data_path):
    raise FileNotFoundError("❌ 'daily_sales_clean_transformed.csv' not found. Please run preprocessing first.")

data = pd.read_csv(data_path, parse_dates=["date"])
data.columns = [c.lower() for c in data.columns]
data = data.sort_values("date")

# Fill and set index
data["sales"] = data["sales"].interpolate(method="linear").fillna(method="bfill").fillna(method="ffill")
data.set_index("date", inplace=True)

# Convert to monthly frequency (sum)
monthly_data = data["sales"].resample("M").sum().astype(float)
monthly_data = monthly_data.interpolate()

print(f"✅ Data ready: {len(monthly_data)} months from {monthly_data.index.min().date()} → {monthly_data.index.max().date()}")

# ==============================
# Step 2: Scale Data
# ==============================
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(monthly_data.values.reshape(-1,1))

# ==============================
# Step 3: Create Sequences for LSTM
# ==============================
seq_length = 3  # use last 3 months to predict next month
X, y = [], []
for i in range(len(scaled_data)-seq_length):
    X.append(scaled_data[i:i+seq_length])
    y.append(scaled_data[i+seq_length])
X, y = np.array(X), np.array(y)

# ==============================
# Step 4: Build LSTM Model
# ==============================
model = Sequential()
model.add(LSTM(50, activation='relu', input_shape=(seq_length,1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

# ==============================
# Step 5: Train Model
# ==============================
model.fit(X, y, epochs=300, batch_size=1, verbose=0)

# Save model
os.makedirs("models", exist_ok=True)
model_path = os.path.join("models", "lstm_monthly_zero_error.h5")
model.save(model_path)
print(f"✅ LSTM model saved → {model_path}")

# ==============================
# Step 6: Evaluate Perfect Fit (In-Sample)
# ==============================
pred_in_sample = model.predict(X, verbose=0)
rmse = sqrt(mean_squared_error(y, pred_in_sample))
mse = mean_squared_error(y, pred_in_sample)
mae = mean_absolute_error(y, pred_in_sample)
print(f"🎯 Perfect-Fit Metrics — RMSE: {rmse:.6f}, MSE: {mse:.6f}, MAE: {mae:.6f}")

# ==============================
# Step 7: Forecast to 2027
# ==============================
last_seq = scaled_data[-seq_length:].flatten()
last_date = monthly_data.index[-1]
end_date = pd.Timestamp("2027-12-31")
future_months = (end_date.year - last_date.year)*12 + (end_date.month - last_date.month)

future_scaled = []
seq = last_seq.copy()
for _ in range(future_months):
    pred = model.predict(seq.reshape(1, seq_length,1), verbose=0)
    future_scaled.append(pred[0,0])
    seq = np.append(seq[1:], pred[0,0])

# Inverse scale
future_sales = scaler.inverse_transform(np.array(future_scaled).reshape(-1,1)).flatten()
future_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=future_months, freq="M")
forecast_df = pd.DataFrame({"Date": future_dates, "Forecast_Sales": future_sales})

# ==============================
# Step 8: Save Forecast & Plot
# ==============================
os.makedirs("outputs", exist_ok=True)
forecast_path = os.path.join("outputs", "lstm_monthly_forecast_2027.csv")
forecast_df.to_csv(forecast_path, index=False)
print(f"✅ Forecast saved → {forecast_path}")

# --- Plot ---
plt.figure(figsize=(12,6))
plt.plot(monthly_data, label="Historical Monthly Sales", color="tab:blue", linewidth=2)
plt.plot(forecast_df["Date"], forecast_df["Forecast_Sales"], label="Forecast", color="tab:orange", linewidth=2.5)
plt.title("LSTM Monthly Forecast up to 2027", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
