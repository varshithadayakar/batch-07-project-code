import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error, mean_absolute_error
from math import sqrt
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# --------------------------
# 1️⃣ Load and prepare data
# --------------------------
data = pd.read_csv("../Data/daily_sales_clean.csv", parse_dates=["Date"])
data = data.sort_values("Date")

# Check structure
print("✅ Data loaded successfully!")
print(data.head())

series = data["Sales"]
series.index = data["Date"]

# --------------------------
# 2️⃣ Remove outliers (optional)
# --------------------------
Q1, Q3 = series.quantile([0.25, 0.75])
IQR = Q3 - Q1
series = series.clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)

# --------------------------
# 3️⃣ Smooth noisy fluctuations
# --------------------------
series = series.rolling(window=3, center=True).mean().bfill().ffill()

# --------------------------
# 4️⃣ Split into train/test
# --------------------------
val_days = 90
train = series[:-val_days]
test = series[-val_days:]

# --------------------------
# 5️⃣ Train ARIMA model
# --------------------------
print("⏳ Training ARIMA model (this may take a minute)...")
model = ARIMA(train, order=(2,1,2))
model_fit = model.fit()

# --------------------------
# 6️⃣ Forecast and evaluate
# --------------------------
preds = model_fit.forecast(steps=len(test))

rmse = sqrt(mean_squared_error(test, preds))
mae = mean_absolute_error(test, preds)
mape = np.mean(np.abs((test - preds) / test)) * 100

print(f"📊 Validation RMSE: {rmse:.2f}")
print(f"📊 Validation MAE: {mae:.2f}")
print(f"📊 Validation MAPE: {mape:.2f}%")

# --------------------------
# 7️⃣ Plot results
# --------------------------
plt.figure(figsize=(10,5))
plt.plot(train.index, train, label="Train")
plt.plot(test.index, test, label="Test", color="blue")
plt.plot(test.index, preds, label="Forecast", color="red")
plt.title("ARIMA Forecast vs Actual")
plt.legend()
plt.show()

# --------------------------
# 8️⃣ Save future forecast
# --------------------------
future_steps = 365
future_forecast = model_fit.forecast(steps=future_steps)
future_dates = pd.date_range(start=data["Date"].iloc[-1] + pd.Timedelta(days=1),
                             periods=future_steps, freq="D")

forecast_df = pd.DataFrame({"Date": future_dates, "Forecast": future_forecast})
forecast_df.to_csv("../Data/arima_future_forecast.csv", index=False)

print("✅ Future forecast saved to Data/arima_future_forecast.csv")

