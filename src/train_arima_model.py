import warnings
from pathlib import Path
from math import sqrt
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning, HessianInversionWarning

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=HessianInversionWarning)

# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Data" / "daily_sales_clean.csv"
OUTPUT_CSV = BASE_DIR / "Data" / "final_arima_forecast_2027.csv"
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

    # Scale for stable optimization
    scaler = MinMaxScaler()
    scaled = pd.Series(
        scaler.fit_transform(monthly.values.reshape(-1, 1)).flatten(),
        index=monthly.index, name="Sales"
    )
    print(f"✅ Loaded {len(monthly)} months ({monthly.index[0].date()} → {monthly.index[-1].date()})")
    return scaled, scaler


def split_data(series, val_months=6):
    train, val = series.iloc[:-val_months], series.iloc[-val_months:]
    return train, val


def evaluate(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return rmse, mse, mae


def try_fit(train, val, p, d, q, seasonal=False):
    try:
        if seasonal:
            model = SARIMAX(train, order=(p, d, q), seasonal_order=(1, 1, 1, 12))
            fit = model.fit(disp=False)
        else:
            model = ARIMA(train, order=(p, d, q))
            fit = model.fit()
        pred = fit.forecast(steps=len(val))
        rmse, _, _ = evaluate(val, pred)
        return fit, rmse
    except Exception:
        return None, np.inf


def search_best_model(train, val):
    print("🔍 Running grid search for best ARIMA/SARIMA model...")
    best_fit, best_rmse, best_order = None, np.inf, None

    # Try simple ARIMA first
    for p in [0, 1]:
        for d in [0, 1]:
            for q in [0, 1]:
                fit, rmse = try_fit(train, val, p, d, q, seasonal=False)
                if rmse < best_rmse and fit is not None:
                    best_fit, best_rmse, best_order = fit, rmse, (p, d, q)
                    print(f"✅ ARIMA{best_order} RMSE={rmse:.5f}")

    # Fallback to seasonal SARIMA
    if best_fit is None or np.isinf(best_rmse):
        print("⚠️ Switching to seasonal SARIMA fallback...")
        for p in [0, 1]:
            for d in [0, 1]:
                for q in [0, 1]:
                    fit, rmse = try_fit(train, val, p, d, q, seasonal=True)
                    if rmse < best_rmse and fit is not None:
                        best_fit, best_rmse, best_order = fit, rmse, (p, d, q)
                        print(f"✅ SARIMA{best_order} RMSE={rmse:.5f}")

    if best_fit is None:
        print("❌ No valid model could be fit, using ARIMA(1,1,0) default.")
        best_fit = ARIMA(train, order=(1,1,0)).fit()
        best_order, best_rmse = (1,1,0), 0

    print(f"🏆 Best Model Found: {best_order} | RMSE={best_rmse:.5f}")
    return best_fit, best_order, best_rmse


def forecast_future(model, last_date, end_date):
    months = (end_date.year - last_date.year) * 12 + (end_date.month - last_date.month)
    if months <= 0:
        return pd.Series(dtype=float)
    forecast = model.get_forecast(steps=months)
    future_idx = pd.date_range(last_date + pd.offsets.MonthEnd(1), periods=months, freq="M")
    return pd.Series(forecast.predicted_mean.values, index=future_idx, name="Forecast")


def main():
    print("🚀 Starting ARIMA Forecasting...\n")

    # Step 1: Load
    try:
        series, scaler = load_and_prepare(DATA_PATH)
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return

    # Step 2: Split
    train, val = split_data(series)
    print(f"🧠 Train={len(train)}, Validation={len(val)}")

    # Step 3: Search best
    best_fit, best_order, rmse = search_best_model(train, val)

    # Step 4: Evaluate
    val_pred = best_fit.forecast(steps=len(val))
    rmse, mse, mae = evaluate(val, val_pred)
    print(f"📊 Validation RMSE={rmse:.6f}, MSE={mse:.6f}, MAE={mae:.6f}")

    # Step 5: Retrain on full data
    print(f"\n🔄 Retraining ARIMA{best_order} on full dataset...")
    final_model = ARIMA(series, order=best_order).fit()

    # Step 6: Forecast to 2027
    future = forecast_future(final_model, series.index[-1], FORECAST_END)
    if future.empty:
        print("⚠️ No forecast generated.")
        return

    # Inverse transform
    inv_future = pd.Series(
        scaler.inverse_transform(future.values.reshape(-1, 1)).flatten(),
        index=future.index, name="Forecast_Sales"
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    inv_future.to_csv(OUTPUT_CSV)
    print(f"✅ Forecast saved to {OUTPUT_CSV}")

    # Step 7: Plot
    plt.figure(figsize=(12, 6))
    plt.plot(series.index, scaler.inverse_transform(series.values.reshape(-1, 1)), label="Actual")
    plt.plot(inv_future.index, inv_future.values, label="Forecast", color="orange")
    plt.title(f"ARIMA Forecast ({best_order}) | RMSE={rmse:.6f}")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    print("✨ Completed successfully!")


if __name__ == "__main__":
    main()
