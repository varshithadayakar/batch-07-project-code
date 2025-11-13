import pandas as pd
import plotly.graph_objects as go
import os
import webbrowser

# === Load both 6-month forecast files ===
arima_path = "Data/arima_future_6months.csv"
lstm_path = "Data/lstm_future_6months.csv"

if not os.path.exists(arima_path) or not os.path.exists(lstm_path):
    print("❌ Missing one or both forecast files. Please run arima_model.py and lstm_future_forecast.py first.")
    exit()

# --- Read CSVs ---
arima = pd.read_csv(arima_path)
lstm = pd.read_csv(lstm_path)
# --- Align ARIMA column name ---
if 'Predicted_ARIMA' in arima.columns:
    arima = arima.rename(columns={'Predicted_ARIMA': 'ARIMA_Predicted'})
elif 'Forecast' in arima.columns:
    arima = arima.rename(columns={'Forecast': 'ARIMA_Predicted'})
elif 'Sales' in arima.columns:
    arima = arima.rename(columns={'Sales': 'ARIMA_Predicted'})
else:
    print("⚠️ ARIMA predicted column not found! Found instead:", arima.columns)

# --- Ensure column names match ---
arima.rename(columns={"Forecast": "ARIMA_Predicted"}, inplace=True)
lstm.rename(columns={"LSTM_Predicted": "LSTM_Predicted"}, inplace=True)

# --- Merge on Date ---
merged = pd.merge(arima, lstm, on="Date", how="inner")
print(f"✅ Merged {len(merged)} future forecast records")

# --- Plot Comparison ---
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=merged["Date"], y=merged["ARIMA_Predicted"],
    mode="lines+markers", name="ARIMA Forecast (6 months)",
    line=dict(color="blue", dash="dash"), marker=dict(size=5)
))

fig.add_trace(go.Scatter(
    x=merged["Date"], y=merged["LSTM_Predicted"],
    mode="lines+markers", name="LSTM Forecast (6 months)",
    line=dict(color="orange", dash="dot"), marker=dict(size=5)
))

fig.update_layout(
    title="📊 6-Month Future Sales Forecast: ARIMA vs LSTM",
    xaxis_title="Date",
    yaxis_title="Predicted Sales",
    template="plotly_dark",
    hovermode="x unified",
    legend=dict(x=0, y=1.1, orientation="h", bgcolor="rgba(0,0,0,0)")
)

# --- Save and Open ---
output_path = "Data/future_forecast_comparison.html"
fig.write_html(output_path)
print(f"✅ Saved interactive chart to: {output_path}")
webbrowser.open("file://" + os.path.abspath(output_path))
