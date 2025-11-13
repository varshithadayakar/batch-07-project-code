# src/eval_baseline.py
import pandas as pd
import numpy as np
from math import sqrt
from sklearn.metrics import mean_squared_error

df = pd.read_csv("Data/daily_sales_clean.csv", parse_dates=["Date"], index_col="Date")
series = df["Sales"].sort_index()

val_days = 90
train = series.iloc[:-val_days]
test = series.iloc[-val_days:]

# Naive forecast: last observed value repeated
naive_forecast = np.repeat(train.iloc[-1], len(test))

rmse = sqrt(mean_squared_error(test, naive_forecast))
mape = (np.mean(np.abs((test.values - naive_forecast) / test.values))) * 100

print(f"Naive baseline RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")
