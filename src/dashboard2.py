import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import timedelta
import warnings, os, webbrowser

warnings.filterwarnings("ignore")

# ─────────────────────────────
# CONFIGURATION
# ─────────────────────────────
DATA_PATH = "Data/train.csv"  # CSV must contain 'Date', 'Store', 'Sales'
STORE_ID = 1
FORECAST_END = pd.to_datetime("2027-12-31")

# ─────────────────────────────
# LOAD AND PREPARE DATA
# ─────────────────────────────
print("📥 Loading data...")
data = pd.read_csv(DATA_PATH, parse_dates=['Date'], low_memory=False, dtype={'StateHoliday': 'str'})
data = data.sort_values(['Store', 'Date']).fillna(0)

store_data = data[data['Store'] == STORE_ID].set_index('Date').asfreq('D')
store_data['Sales'] = store_data['Sales'].replace(0, np.nan).ffill().bfill()

print(f"✅ Loaded store {STORE_ID} with {len(store_data)} records")
print(f"📅 Date range: {store_data.index[0].date()} → {store_data.index[-1].date()}")

# ─────────────────────────────
# SPLIT TRAIN/TEST DATA
# ─────────────────────────────
train = store_data.iloc[:-90]
test = store_data.iloc[-90:]

# ─────────────────────────────
# AUTO ARIMA MODEL (Automatic tuning)
# ─────────────────────────────
print("\n🔍 Finding best ARIMA parameters automatically...")
model = auto_arima(
    train['Sales'],
    start_p=0, start_q=0,
    max_p=5, max_q=5,
    d=None, seasonal=True, m=7,  # weekly seasonality
    start_P=0, start_Q=0, max_P=3, max_Q=3,
    D=1,
    trace=True,
    error_action='ignore',
    suppress_warnings=True,
    stepwise=True,
    n_fits=25
)

print(f"🏆 Best Model Selected: {model.summary().tables[0].as_html() if hasattr(model.summary(), 'tables') else model.order}")

# ─────────────────────────────
# FORECAST UNTIL 2027
# ─────────────────────────────
last_date = store_data.index[-1]
steps = (FORECAST_END - last_date).days
print(f"📈 Forecasting from {last_date.date()} → {FORECAST_END.date()} ({steps} days)")

# Forecast test period for validation
test_pred = model.predict(n_periods=len(test))
rmse = np.sqrt(mean_squared_error(test['Sales'], test_pred))
mae = mean_absolute_error(test['Sales'], test_pred)

# Forecast future until 2027
forecast, conf_int = model.predict(n_periods=steps, return_conf_int=True)
forecast_index = pd.date_range(start=last_date + timedelta(days=1), periods=steps, freq='D')

forecast_df = pd.DataFrame({
    'Forecast': forecast,
    'Lower': conf_int[:, 0],
    'Upper': conf_int[:, 1]
}, index=forecast_index)

# ─────────────────────────────
# SAVE FORECAST RESULTS
# ─────────────────────────────
os.makedirs("Data", exist_ok=True)
results_path = f"Data/autoarima_store{STORE_ID}_forecast_2027.csv"
forecast_df.reset_index().rename(columns={'index': 'Date'}).to_csv(results_path, index=False)
print(f"✅ Forecast saved → {results_path}")

# ─────────────────────────────
# VISUALIZE DASHBOARD
# ─────────────────────────────
fig = go.Figure()

# Training data
fig.add_trace(go.Scatter(x=train.index, y=train['Sales'], mode='lines',
                         name='Training Data', line=dict(color='blue')))

# Actual Test data
fig.add_trace(go.Scatter(x=test.index, y=test['Sales'], mode='lines',
                         name='Actual Test Data', line=dict(color='green')))

# Predicted Test data
fig.add_trace(go.Scatter(x=test.index, y=test_pred, mode='lines',
                         name='ARIMA Predicted', line=dict(color='orange', dash='dot')))

# Future Forecast
fig.add_trace(go.Scatter(x=forecast_index, y=forecast_df['Forecast'],
                         mode='lines', name='Forecast to 2027',
                         line=dict(color='red', width=2)))

# Confidence Interval
fig.add_trace(go.Scatter(
    x=forecast_index.tolist() + forecast_index[::-1].tolist(),
    y=forecast_df['Upper'].tolist() + forecast_df['Lower'][::-1].tolist(),
    fill='toself', fillcolor='rgba(255,165,0,0.2)',
    line=dict(color='rgba(255,165,0,0)'), name='95% Confidence Interval'
))

fig.update_layout(
    title=f"📈 Store {STORE_ID} - Auto ARIMA Forecast Until 2027",
    xaxis_title="Date",
    yaxis_title="Sales",
    template="plotly_dark",
    legend=dict(x=0, y=1),
    hovermode="x unified"
)

# Add metrics
fig.add_annotation(
    text=f"<b>RMSE:</b> {rmse:.2f}<br><b>MAE:</b> {mae:.2f}",
    showarrow=False, xref="paper", yref="paper",
    x=0.98, y=0.05,
    align="right",
    bgcolor="rgba(0,0,0,0.6)",
    bordercolor="orange",
    borderwidth=1,
    font=dict(color="white")
)

# Save interactive dashboard
html_path = f"Data/autoarima_dashboard_store{STORE_ID}.html"
fig.write_html(html_path)
print(f"🖥️ Dashboard saved → {html_path}")
webbrowser.open("file://" + os.path.abspath(html_path))

print(f"\n✨ Forecasting completed successfully | RMSE={rmse:.2f}, MAE={mae:.2f}")
