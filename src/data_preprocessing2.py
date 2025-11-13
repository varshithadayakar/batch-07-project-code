# src/data_preprocessing.py
import pandas as pd
import matplotlib.pyplot as plt
import os

# ---------- CONFIG ----------
RAW_PATH = "Data/train.csv"
OUTPUT_PATH = "Data/daily_sales_clean.csv"
# ----------------------------

def main():
    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"File not found: {RAW_PATH}")

    print("📂 Loading raw data...")
    df = pd.read_csv(RAW_PATH, parse_dates=["Date"])

    if "Sales" not in df.columns:
        raise ValueError("CSV must contain a 'Sales' column.")

    # ✅ Aggregate total daily sales
    daily_sales = df.groupby("Date")["Sales"].sum().sort_index()

    # ✅ Fill missing dates (important for time-series models)
    daily_sales = daily_sales.asfreq("D").interpolate()

    # ✅ Save cleaned data
    os.makedirs("Data", exist_ok=True)
    daily_sales.to_csv(OUTPUT_PATH, header=["Sales"])
    print(f"✅ Cleaned data saved to {OUTPUT_PATH}")
    print(f"📅 Date range: {daily_sales.index.min().date()} → {daily_sales.index.max().date()} ({len(daily_sales)} days)")

    # ✅ Plot
    plt.figure(figsize=(12, 5))
    plt.plot(daily_sales, label="Total Daily Sales")
    plt.title("Rossmann Daily Sales Trend (Cleaned)")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
