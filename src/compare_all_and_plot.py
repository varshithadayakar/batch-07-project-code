import pandas as pd
import plotly.graph_objects as go
import os
import webbrowser
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# === Load model forecast files ===
arima_path = "Data/arima_store1_predictions.csv"
lstm_path = "Data/lstm_store1_predictions.csv"

if not os.path.exists(arima_path) or not os.path.exists(lstm_path):
    print("❌ Missing forecast files! Please run arima_model.py and lstm_model.py first.")
    exit()

# --- Read both CSVs ---
arima = pd.read_csv(arima_path)
lstm = pd.read_csv(lstm_path)

# --- Fix column names ---
if 'Predicted' in arima.columns:
    arima.rename(columns={'Predicted': 'ARIMA_Predicted'}, inplace=True)
elif 'Predicted_ARIMA' in arima.columns:
    arima.rename(columns={'Predicted_ARIMA': 'ARIMA_Predicted'}, inplace=True)

if 'Date' not in arima.columns or 'Date' not in lstm.columns:
    print("❌ Missing 'Date' column in one of the files. Check CSV structure.")
    exit()

# --- Convert Date columns ---
arima['Date'] = pd.to_datetime(arima['Date'])
lstm['Date'] = pd.to_datetime(lstm['Date'])

# --- Print info for debugging ---
print("✅ ARIMA columns:", list(arima.columns))
print("✅ LSTM columns:", list(lstm.columns))
print(f"📅 ARIMA date range: {arima['Date'].min()} → {arima['Date'].max()}")
print(f"📅 LSTM date range: {lstm['Date'].min()} → {lstm['Date'].max()}")

# --- Merge datasets ---
merged = pd.merge(lstm, arima[['Date', 'ARIMA_Predicted']], on='Date', how='inner')
print(f"✅ Merged dataset with {len(merged)} records")

# --- Handle empty merge case ---
if merged.empty:
    print("\n❌ The merged dataset is empty!")
    print("🔍 Possible reasons:")
    print("   - Date ranges between ARIMA and LSTM don’t overlap.")
    print("   - Different date formats or missing values.")
    print("\n🩵 Try changing merge method to 'outer' to visualize both even if dates differ.")
    merged = pd.merge(lstm, arima[['Date', 'ARIMA_Predicted']], on='Date', how='outer').sort_values('Date')
    print(f"➡️ Outer merge result: {len(merged)} rows")
    merged['Actual'] = merged['Actual'].fillna(method='ffill').fillna(method='bfill')
    merged['LSTM_Predicted'] = merged['LSTM_Predicted'].fillna(method='ffill').fillna(method='bfill')
    merged['ARIMA_Predicted'] = merged['ARIMA_Predicted'].fillna(method='ffill').fillna(method='bfill')

# --- Calculate metrics safely ---
def calculate_metrics(actual, predicted):
    mask = ~actual.isna() & ~predicted.isna()
    if mask.sum() == 0:
        return np.nan, np.nan
    mae = mean_absolute_error(actual[mask], predicted[mask])
    rmse = np.sqrt(mean_squared_error(actual[mask], predicted[mask]))
    return mae, rmse

mae_lstm, rmse_lstm = calculate_metrics(merged['Actual'], merged['LSTM_Predicted'])
mae_arima, rmse_arima = calculate_metrics(merged['Actual'], merged['ARIMA_Predicted'])

print(f"\n📈 LSTM  -> MAE: {mae_lstm:.2f}, RMSE: {rmse_lstm:.2f}")
print(f"📊 ARIMA -> MAE: {mae_arima:.2f}, RMSE: {rmse_arima:.2f}")

# --- Plotting ---
fig = go.Figure()

# Actual
fig.add_trace(go.Scatter(
    x=merged['Date'], y=merged['Actual'],
    mode='lines+markers', name='Actual Sales',
    line=dict(color='green', width=2), marker=dict(size=4)
))

# LSTM
fig.add_trace(go.Scatter(
    x=merged['Date'], y=merged['LSTM_Predicted'],
    mode='lines+markers',
    name=f'LSTM Forecast (RMSE={rmse_lstm:.2f})',
    line=dict(color='orange', width=2, dash='dot'),
    marker=dict(size=4)
))

# ARIMA
fig.add_trace(go.Scatter(
    x=merged['Date'], y=merged['ARIMA_Predicted'],
    mode='lines+markers',
    name=f'ARIMA Forecast (RMSE={rmse_arima:.2f})',
    line=dict(color='deepskyblue', width=2, dash='dash'),
    marker=dict(size=4)
))

# --- Layout ---
fig.update_layout(
    title="📊 ARIMA vs LSTM - Sales Forecast Comparison (Store 1)",
    xaxis_title="Date",
    yaxis_title="Sales",
    template="plotly_dark",
    legend=dict(x=0, y=1.05, orientation="h", bgcolor="rgba(0,0,0,0)"),
    hovermode="x unified",
    height=600
)

# --- Save and open ---
output_path = "Data/compare_store1_plot.html"
fig.write_html(output_path)
print(f"\n✅ Interactive comparison chart saved to: {output_path}")
webbrowser.open("file://" + os.path.abspath(output_path))
