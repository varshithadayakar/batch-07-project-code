# src/lstm_future_forecast.py
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# ✅ Load your existing dataset (same one used for training)
data = pd.read_csv("Data/train.csv", parse_dates=["Date"])

# Use aggregated sales per day
daily_sales = data.groupby("Date")["Sales"].sum()
daily_sales = daily_sales.sort_index().asfreq("D").fillna(0)

# ✅ Normalize data for LSTM
scaler = MinMaxScaler(feature_range=(0, 1))
data_scaled = scaler.fit_transform(daily_sales.values.reshape(-1, 1))

# ✅ Load trained model
model = load_model("Models/lstm_store1.h5", compile=False)


# ✅ Use last 60 days as seed
last_window = data_scaled[-60:]
future_preds = []

for i in range(180):  # 180 days ≈ 6 months
    pred = model.predict(last_window.reshape(1, 60, 1), verbose=0)
    future_preds.append(pred[0, 0])
    last_window = np.append(last_window[1:], pred)[-60:]

# ✅ Inverse transform predictions
future_preds = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))

# ✅ Generate future dates
last_date = daily_sales.index[-1]
future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=180, freq="D")

# ✅ Save to CSV
future_df = pd.DataFrame({
    "Date": future_dates,
    "LSTM_Predicted": future_preds.flatten()
})
future_df.to_csv("Data/lstm_future_6months.csv", index=False)
print("✅ Saved 6-month LSTM forecast to Data/lstm_future_6months.csv")
