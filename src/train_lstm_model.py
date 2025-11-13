import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from math import sqrt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

warnings.filterwarnings("ignore")

# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Data" / "daily_sales_clean.csv"
OUTPUT_CSV = BASE_DIR / "Data" / "final_lstm_forecast_2027.csv"
FORECAST_END = pd.to_datetime("2027-12-31")
# -------------------------------

def load_and_prepare(path: Path):
    print(f"📂 Loading data from: {path}")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path, parse_dates=["Date"])
    if "Sales" not in df.columns:
        raise ValueError("CSV must have 'Date' and 'Sales' columns.")

    df = df.groupby("Date")["Sales"].sum().sort_index()
    df = df.asfreq("D").ffill().bfill()

    # Convert to monthly
    monthly = df.resample("M").sum()

    scaler = MinMaxScaler()
    scaled = pd.Series(
        scaler.fit_transform(monthly.values.reshape(-1, 1)).flatten(),
        index=monthly.index, name="Sales"
    )
    print(f"✅ Loaded {len(monthly)} months ({monthly.index[0].date()} → {monthly.index[-1].date()})")
    return scaled, scaler

def split_data(series, val_months=6):
    train, val = series.iloc[:-val_months], series.iloc[-val_months:]
    return train.values, val.values

def create_sequences(data, seq_length=3):
    X, y = [], []
    for i in range(len(data)-seq_length):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length])
    return np.array(X), np.array(y)

def evaluate(y_true, y_pred):
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mse, mae

def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, activation='relu', input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

def forecast_future_lstm(model, last_sequence, n_months):
    forecast = []
    # Reshape last_sequence to 2D: (timesteps, features)
    seq = last_sequence.reshape(-1,1)
    for _ in range(n_months):
        pred = model.predict(seq[np.newaxis, :, :], verbose=0)
        forecast.append(pred[0,0])
        # Update sequence for next step
        seq = np.append(seq[1:], pred[0,0]).reshape(-1,1)
    return np.array(forecast)

def main():
    print("🚀 Starting LSTM Forecasting...\n")

    # Step 1: Load
    series, scaler = load_and_prepare(DATA_PATH)

    # Step 2: Split
    train_vals, val_vals = split_data(series)
    print(f"🧠 Train={len(train_vals)}, Validation={len(val_vals)}")

    # Step 3: Prepare sequences
    seq_length = 3
    X_train, y_train = create_sequences(train_vals, seq_length)
    X_val, y_val = create_sequences(np.concatenate([train_vals[-seq_length:], val_vals]), seq_length)

    # Reshape for LSTM [samples, timesteps, features]
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))

    # Step 4: Build and train model
    model = build_lstm_model((seq_length, 1))
    model.fit(X_train, y_train, epochs=200, batch_size=1, verbose=0)

    # Step 5: Validate
    val_pred = model.predict(X_val, verbose=0).flatten()
    rmse, mse, mae = evaluate(y_val, val_pred)
    print(f"📊 Validation RMSE={rmse:.6f}, MSE={mse:.6f}, MAE={mae:.6f}")

    # Step 6: Forecast to 2027
    months_to_forecast = (FORECAST_END.year - series.index[-1].year)*12 + (FORECAST_END.month - series.index[-1].month)
    last_seq = series.values[-seq_length:]
    future_scaled = forecast_future_lstm(model, last_seq, months_to_forecast)

    # Inverse transform
    future_sales = scaler.inverse_transform(future_scaled.reshape(-1,1)).flatten()
    future_idx = pd.date_range(series.index[-1]+pd.offsets.MonthEnd(1), periods=months_to_forecast, freq='M')
    forecast_series = pd.Series(future_sales, index=future_idx, name="Forecast_Sales")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    forecast_series.to_csv(OUTPUT_CSV)
    print(f"✅ Forecast saved to {OUTPUT_CSV}")

    # Step 7: Plot
    plt.figure(figsize=(12,6))
    plt.plot(series.index, scaler.inverse_transform(series.values.reshape(-1,1)), label='Actual')
    plt.plot(forecast_series.index, forecast_series.values, label='Forecast', color='orange')
    plt.title(f"LSTM Forecast | Validation RMSE={rmse:.6f}")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    print("✨ Completed successfully!")

if __name__ == "__main__":
    main()
