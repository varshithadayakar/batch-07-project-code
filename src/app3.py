# src/app.py
import streamlit as st
import pandas as pd
import numpy as np
import os
from math import sqrt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from pmdarima import auto_arima
import plotly.express as px
import warnings

warnings.filterwarnings("ignore")

# -------------------------------------------------
# Streamlit Configuration
# -------------------------------------------------
st.set_page_config(page_title="⚡ Scaled Forecasting to 2027", layout="wide")
st.title("🛒 Scaled Store-Sales Forecast (Auto ARIMA + LSTM) → 2027")

# -------------------------------------------------
# File Upload
# -------------------------------------------------
uploaded_file = st.file_uploader("📂 Upload CSV with 'Date' and 'Sales'", type="csv")

@st.cache_resource
def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(16),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


if uploaded_file:
    # -------------------------------------------------
    # Step 1  Preprocessing
    # -------------------------------------------------
    data = pd.read_csv(uploaded_file, parse_dates=["Date"])
    data.columns = [c.strip().capitalize() for c in data.columns]
    if "Date" not in data.columns or "Sales" not in data.columns:
        st.error("❌ CSV must contain columns 'Date' and 'Sales'")
        st.stop()

    data = data.groupby("Date")["Sales"].sum().sort_index()
    data = data.asfreq("D").interpolate("linear").bfill().ffill()

    # Convert to monthly frequency for 2027 horizon
    data = data.resample("M").sum()
    st.success(f"✅ Loaded {len(data)} months of data ({data.index.min().date()} → {data.index.max().date()})")

    st.write("### 🧾 Monthly Aggregated Data Preview")
    st.dataframe(data.tail())

    # -------------------------------------------------
    # Step 2  Scaling
    # -------------------------------------------------
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
    scaled_series = pd.Series(scaled_data.flatten(), index=data.index, name="Scaled_Sales")

    # Split 80/20
    split = int(len(scaled_series) * 0.8)
    train, test = scaled_series[:split], scaled_series[split:]

    # -------------------------------------------------
    # Step 3  Model Selection
    # -------------------------------------------------
    model_choice = st.radio("Select forecasting model:", ["Auto ARIMA", "LSTM"])
    compare_models = st.checkbox("📈 Compare both models")

    if st.button("🚀 Run Forecast to 2027"):
        forecast_dfs, metrics = {}, {}
        forecast_end = pd.Timestamp("2027-12-31")
        total_months = (forecast_end.year - data.index[-1].year) * 12 + (forecast_end.month - data.index[-1].month)

        # -------------------------------------------------
        # AUTO ARIMA
        # -------------------------------------------------
        if model_choice == "Auto ARIMA" or compare_models:
            st.info("🔧 Training Auto ARIMA on scaled monthly data…")
            try:
                model = auto_arima(
                    train,
                    start_p=0, start_q=0,
                    max_p=4, max_q=4,
                    m=12, seasonal=True,
                    d=None, D=1,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action="ignore"
                )

                preds = model.predict(n_periods=len(test))
                rmse = sqrt(mean_squared_error(test, preds))
                mse = mean_squared_error(test, preds)

                # Future forecast → Dec 2027
                future_forecast = model.predict(n_periods=total_months)
                future_dates = pd.date_range(data.index[-1] + pd.offsets.MonthEnd(1),
                                             periods=total_months, freq="M")

                arima_df = pd.DataFrame({
                    "Date": np.concatenate([data.index, future_dates]),
                    "Scaled_Forecast": np.concatenate([scaled_series.values, future_forecast]),
                    "Model": "Auto ARIMA"
                })

                forecast_dfs["Auto ARIMA"] = arima_df
                metrics["Auto ARIMA"] = {"Scaled_RMSE": rmse, "Scaled_MSE": mse}
                st.success(f"✅ Auto ARIMA done | Scaled RMSE={rmse:.5f} | Scaled MSE={mse:.5f}")

            except Exception as e:
                st.error(f"⚠️ Auto ARIMA error: {e}")

        # -------------------------------------------------
        # LSTM
        # -------------------------------------------------
        if model_choice == "LSTM" or compare_models:
            st.info("🔧 Training LSTM on scaled monthly data…")

            lookback = 12
            X, y = [], []
            for i in range(lookback, len(scaled_data)):
                X.append(scaled_data[i - lookback:i])
                y.append(scaled_data[i])
            X, y = np.array(X), np.array(y)

            split_idx = int(len(X) * 0.8)
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            model_path = "models/lstm_monthly_scaled.keras"
            os.makedirs("models", exist_ok=True)

            if os.path.exists(model_path):
                lstm = load_model(model_path)
                st.info("📂 Loaded cached LSTM model.")
            else:
                lstm = build_lstm_model((lookback, 1))
                lstm.fit(X_train, y_train, epochs=15, batch_size=8, verbose=0)
                lstm.save(model_path)
                st.success("✅ LSTM model trained and saved.")

            preds = lstm.predict(X_test, verbose=0)
            rmse = sqrt(mean_squared_error(y_test, preds))
            mse = mean_squared_error(y_test, preds)

            # Forecast → Dec 2027
            last_seq = scaled_data[-lookback:]
            future_preds = []
            for _ in range(total_months):
                pred = lstm.predict(last_seq.reshape(1, lookback, 1), verbose=0)
                future_preds.append(pred[0, 0])
                last_seq = np.append(last_seq[1:], pred)
            future_preds = np.clip(future_preds, 0, 1)  # keep within 0–1

            future_dates = pd.date_range(data.index[-1] + pd.offsets.MonthEnd(1),
                                         periods=total_months, freq="M")

            lstm_df = pd.DataFrame({
                "Date": np.concatenate([data.index, future_dates]),
                "Scaled_Forecast": np.concatenate([scaled_series.values, future_preds]),
                "Model": "LSTM"
            })

            forecast_dfs["LSTM"] = lstm_df
            metrics["LSTM"] = {"Scaled_RMSE": rmse, "Scaled_MSE": mse}
            st.success(f"✅ LSTM done | Scaled RMSE={rmse:.5f} | Scaled MSE={mse:.5f}")

        # -------------------------------------------------
        # Step 4  Visualization
        # -------------------------------------------------
        all_forecasts = pd.concat(forecast_dfs.values())
        fig = px.line(all_forecasts, x="Date", y="Scaled_Forecast", color="Model",
                      title="📈 Scaled Monthly Forecast to Dec 2027",
                      labels={"Scaled_Forecast": "Scaled Sales (0 – 1)"})
        fig.update_traces(line=dict(width=3))
        st.plotly_chart(fig, use_container_width=True)

        # -------------------------------------------------
        # Step 5  Metrics
        # -------------------------------------------------
        st.write("### 📊 Scaled Model Performance (Closer to 0 = Better)")
        st.dataframe(pd.DataFrame(metrics).T.style.format({"Scaled_RMSE": "{:.5f}", "Scaled_MSE": "{:.5f}"}))

        # -------------------------------------------------
        # Step 6  Download Forecasts
        # -------------------------------------------------
        os.makedirs("outputs", exist_ok=True)
        for name, df in forecast_dfs.items():
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"📥 Download {name} Scaled Forecast CSV",
                data=csv,
                file_name=f"{name}_scaled_forecast_2027.csv",
                mime="text/csv"
            )

else:
    st.info("⬆️ Upload a CSV file to begin forecasting to 2027.")
