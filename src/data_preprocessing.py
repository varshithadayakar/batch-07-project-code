# src/preprocess_sales_data.py
import pandas as pd
import os

# ✅ Define file paths
RAW_PATH = os.path.join("Data", "train.csv")
CLEAN_PATH = os.path.join("Data", "daily_sales_clean.csv")

# ✅ Load raw dataset
print(f"Loading {RAW_PATH} ...")
df = pd.read_csv(RAW_PATH, parse_dates=['Date'])

# ✅ Basic checks
print("✅ Raw data loaded successfully!")
print(df.head())
print(df.info())

# ✅ Drop duplicates and missing values
df.drop_duplicates(inplace=True)
df.dropna(subset=['Date', 'Sales'], inplace=True)

# ✅ Aggregate daily total sales (sum over all stores)
daily_sales = df.groupby("Date")["Sales"].sum().reset_index()

# ✅ Sort by date
daily_sales = daily_sales.sort_values("Date")

# ✅ Handle missing dates — fill with previous day’s sales
full_dates = pd.date_range(start=daily_sales["Date"].min(), end=daily_sales["Date"].max(), freq='D')
daily_sales = daily_sales.set_index("Date").reindex(full_dates)
daily_sales.index.name = "Date"
daily_sales["Sales"].fillna(method='ffill', inplace=True)

# ✅ Save cleaned dataset
os.makedirs("Data", exist_ok=True)
daily_sales.to_csv(CLEAN_PATH)

print(f"✅ Cleaned data saved successfully at: {CLEAN_PATH}")
print(daily_sales.head())
print(daily_sales.tail())
