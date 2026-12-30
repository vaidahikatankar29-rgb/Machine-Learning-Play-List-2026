"""
make_dataset.py
Creates data/company_sales.csv : 200 months of advertising budget and sales.
You only need to run this once. The CSV is already included in the project.

Columns
  month              : month of the record (Jan-2010 onwards)
  tv_ads             : TV advertising budget for the month (Rs. thousand)
  radio_ads          : Radio advertising budget (Rs. thousand)
  social_media_ads   : Social media (Instagram, Facebook, YouTube) budget (Rs. thousand)
  newspaper_ads      : Newspaper advertising budget (Rs. thousand)
  sales              : Sales for the month (Rs. lakh)  <- target we want to predict
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 200

tv = rng.uniform(10, 300, n).round(1)
radio = rng.uniform(0, 50, n).round(1)
social = rng.uniform(5, 120, n).round(1)
# Newspaper budget is often planned together with radio, so the two move together a little
newspaper = np.clip(0.9 * radio + rng.normal(25, 18, n), 0, 110).round(1)

# The "true" business rule hidden inside the data (the model has to discover it)
sales = (2.5 + 0.045 * tv + 0.18 * radio + 0.06 * social + 0.0 * newspaper
         + rng.normal(0, 1.2, n)).round(2)

df = pd.DataFrame({
    "month": pd.date_range("2010-01-01", periods=n, freq="MS").strftime("%b-%Y"),
    "tv_ads": tv,
    "radio_ads": radio,
    "social_media_ads": social,
    "newspaper_ads": newspaper,
    "sales": sales,
})

# Real data is never perfect: add a few missing values and duplicate rows for practice
for col, rows in {"radio_ads": [17, 88], "social_media_ads": [45], "newspaper_ads": [130]}.items():
    df.loc[rows, col] = np.nan
df = pd.concat([df, df.iloc[[10, 150]]], ignore_index=True)

df.to_csv("data/company_sales.csv", index=False)
print("Saved data/company_sales.csv with", len(df), "rows")
