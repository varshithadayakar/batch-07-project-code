import pandas as pd
import plotly.graph_objects as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import numpy as np
import webbrowser, os

# ---- Load dataset ----
data = pd.read_csv("Data/train.csv", parse_dates=['Date'], low_memory=False, dtype={'StateHoliday': 'str'})

data = data.sort_values(['Store', 'Date'])
data = data.fillna(0)

# ---- Select one store ----
store_id = 1  # You can change this
store_data = data[data['Store'] == store_id].set_index('Date').asfreq('D')
store_data['Sales'] = store_data['Sales'].ffill()

# ---- Split train/test ----
train = store_data.iloc[:-90]
test = store_data.iloc[-90:]

# ---- Train SARIMA model ----
model = SARIMAX(train['Sales'], order=(1,1,1), seasonal_order=(1,1,1,7))
model_fit = model.fit(disp=False)

# ---- Forecast test period ----
forecast = model_fit.forecast(steps=len(test))

# ---- Forecast next 30 days ----
start_date = test.index[-1] + pd.Timedelta(days=1)
future_dates = pd.date_range(start=start_date, periods=30, freq='D')
future_forecast = model_fit.forecast(steps=len(test) + 30)

# ---- Evaluate performance ----
rmse_value = np.sqrt(mean_squared_error(test['Sales'], forecast))
mape_value = mean_absolute_percentage_error(test['Sales'], forecast) * 100

print(f"✅ RMSE: {rmse_value:.2f}")
print(f"✅ MAPE: {mape_value:.2f}%")

print("Training ends on:", train.index[-1])
print("Forecast starts on:", future_dates[0])
print("Forecast ends on:", future_dates[-1])

# ---- Create interactive chart ----
fig = go.Figure()

# Training data
fig.add_trace(go.Scatter(x=train.index, y=train['Sales'], mode='lines',
                         name='Train Data', line=dict(color='blue')))

# Actual test data
fig.add_trace(go.Scatter(x=test.index, y=test['Sales'], mode='lines',
                         name='Actual Test Data', line=dict(color='green')))

# Forecasted data (including 30-day future)
fig.add_trace(go.Scatter(x=future_dates, y=future_forecast[-30:], mode='lines',
                         name='Predicted + 30-Day Forecast',
                         line=dict(color='orange', dash='dash')))

# ---- Customize chart ----
fig.update_layout(
    title=f"📈 Store {store_id} - Sales Forecast Dashboard (Zoomed on Recent Period)",
    xaxis_title="Date",
    yaxis_title="Sales",
    template="plotly_dark",
    legend=dict(x=0, y=1, bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(range=[train.index[-180], future_dates[-1]])  # zoom in on last 6 months
)

# ---- Shade forecast period ----
fig.add_vrect(
    x0=test.index[-1], x1=future_dates[-1],
    fillcolor="orange", opacity=0.1,
    layer="below", line_width=0,
    annotation_text="Forecast Period", annotation_position="top left"
)

# ---- Add performance annotation ----
fig.add_annotation(
    xref="paper", yref="paper",
    x=0.98, y=0.05,
    text=f"<b>RMSE:</b> {rmse_value:.2f}<br><b>MAPE:</b> {mape_value:.2f}%",
    showarrow=False,
    align="right",
    bgcolor="rgba(0,0,0,0.5)",
    bordercolor="orange",
    borderwidth=1,
    font=dict(color="white")
)
# ---- Save ARIMA forecast results to CSV ----
results_df = pd.DataFrame({
    "Date": future_dates,
    "Predicted_ARIMA": future_forecast[-30:]
})
results_df.to_csv("Data/arima_store1_predictions.csv", index=False)
print("✅ ARIMA forecast saved to Data/arima_store1_predictions.csv")

# ---- Show dashboard ----
fig.show()

# ---- Force open in browser ----
tmpfile = os.path.abspath("forecast_dashboard.html")
fig.write_html(tmpfile)
webbrowser.open("file://" + tmpfile)
