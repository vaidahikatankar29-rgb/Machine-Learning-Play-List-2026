"""
train.py  -  DataWhiz Academy
Multiple Linear Regression: predict monthly SALES from advertising budgets.

    sales = b0 + b1*tv_ads + b2*radio_ads + b3*social_media_ads + b4*newspaper_ads

Run:  python train.py
Output:
    model/sales_model.joblib   (trained model, used by app.py)
    model/model_info.json      (scores and coefficients, shown in app.py)
"""
import json

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

FEATURES = ["tv_ads", "radio_ads", "social_media_ads", "newspaper_ads"]
TARGET = "sales"


def line(title):
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


# ---------------------------------------------------------------
# STEP 1: Load the data
# ---------------------------------------------------------------
df = pd.read_csv("data/company_sales.csv")
line("STEP 1: Data loaded")
print("Rows, columns:", df.shape)
print(df.head())

# ---------------------------------------------------------------
# STEP 2: Clean the data
# ---------------------------------------------------------------
line("STEP 2: Cleaning")
print("Duplicate rows :", df.duplicated().sum())
df = df.drop_duplicates()

print("Missing values per column:")
print(df.isnull().sum())
# Fill a missing budget with the median (middle value) of that column
for col in FEATURES:
    df[col] = df[col].fillna(df[col].median())
print("Rows after cleaning:", len(df))

# ---------------------------------------------------------------
# STEP 3: Quick look - which ad channel moves with sales?
# ---------------------------------------------------------------
line("STEP 3: Correlation of each budget with sales")
print(df[FEATURES + [TARGET]].corr()[TARGET].round(3).sort_values(ascending=False))

# ---------------------------------------------------------------
# STEP 4: Split into X (inputs) and y (output), then train / test
# ---------------------------------------------------------------
X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
line("STEP 4: Train / test split")
print("Training rows:", len(X_train), "| Testing rows:", len(X_test))

# ---------------------------------------------------------------
# STEP 5: Train the Multiple Linear Regression model
# ---------------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

line("STEP 5: Model equation")
print(f"Intercept (b0): {model.intercept_:.4f}")
for name, coef in zip(FEATURES, model.coef_):
    print(f"{name:<18}: {coef:.4f}  -> Rs.1,000 more on {name} changes sales by "
          f"Rs.{coef * 100000:,.0f}")

# ---------------------------------------------------------------
# STEP 6: Evaluate on the test data (data the model has never seen)
# ---------------------------------------------------------------
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
n, p = X_test.shape
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
cv_r2 = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")

line("STEP 6: Model performance on test data")
print(f"R2 score       : {r2:.3f}")
print(f"Adjusted R2    : {adj_r2:.3f}")
print(f"MAE            : {mae:.3f} lakh")
print(f"RMSE           : {rmse:.3f} lakh")
print(f"5-fold CV R2   : {cv_r2.mean():.3f} (+/- {cv_r2.std():.3f})")

compare = pd.DataFrame({"actual": y_test.values, "predicted": y_pred.round(2)})
print("\nFirst 5 test months, actual vs predicted:")
print(compare.head())

# ---------------------------------------------------------------
# STEP 7: Statistics check - which budgets really matter? (p-values)
# ---------------------------------------------------------------
ols = sm.OLS(y_train, sm.add_constant(X_train)).fit()
line("STEP 7: p-values (below 0.05 = the channel really affects sales)")
print(ols.pvalues.round(4))

X_const = sm.add_constant(X_train)   # VIF needs the constant column too
vif = {col: round(variance_inflation_factor(X_const.values, i + 1), 2)
       for i, col in enumerate(FEATURES)}
line("STEP 8: VIF (below 5 = no serious multicollinearity)")
for k, v in vif.items():
    print(f"{k:<18}: {v}")

# ---------------------------------------------------------------
# STEP 9: Save the model and its details
# ---------------------------------------------------------------
joblib.dump(model, "model/sales_model.joblib")
info = {
    "features": FEATURES,
    "intercept": round(float(model.intercept_), 4),
    "coefficients": {f: round(float(c), 4) for f, c in zip(FEATURES, model.coef_)},
    "p_values": {f: round(float(ols.pvalues[f]), 4) for f in FEATURES},
    "vif": vif,
    "r2": round(r2, 4),
    "adj_r2": round(adj_r2, 4),
    "mae": round(mae, 4),
    "rmse": round(float(rmse), 4),
    "cv_r2": round(float(cv_r2.mean()), 4),
    "train_rows": len(X_train),
    "test_rows": len(X_test),
    "ranges": {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES},
}
with open("model/model_info.json", "w") as f:
    json.dump(info, f, indent=2)

line("DONE")
print("Saved model/sales_model.joblib and model/model_info.json")
print("Now run:  streamlit run app.py")
