"""
app.py  -  DataWhiz Academy
Streamlit web app for the Sales Prediction model (Multiple Linear Regression).

Run:  streamlit run app.py
(Run python train.py first so that the model/ folder has the saved model.)
"""
import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DataWhiz Sales Predictor", page_icon="📈", layout="wide")


# ---------- Load the trained model once and keep it in memory ----------
@st.cache_resource
def load_model():
    with open("model/model_info.json") as f:
        info = json.load(f)
    try:
        model = joblib.load("model/sales_model.joblib")
    except Exception:
        # Saved with a different scikit-learn version? Retrain quickly from the CSV.
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
        df = pd.read_csv("data/company_sales.csv").drop_duplicates()
        df[info["features"]] = df[info["features"]].fillna(df[info["features"]].median())
        X_train, _, y_train, _ = train_test_split(df[info["features"]], df["sales"],
                                                  test_size=0.2, random_state=42)
        model = LinearRegression().fit(X_train, y_train)
    return model, info


model, info = load_model()
FEATURES = info["features"]
LABELS = {
    "tv_ads": "TV ads",
    "radio_ads": "Radio ads",
    "social_media_ads": "Social media ads",
    "newspaper_ads": "Newspaper ads",
}


def predict(tv, radio, social, newspaper):
    row = pd.DataFrame([[tv, radio, social, newspaper]], columns=FEATURES)
    return float(model.predict(row)[0])


# ---------- Header ----------
st.title("📈 Monthly Sales Predictor")
st.caption("DataWhiz Academy, Nagpur  |  Multiple Linear Regression project")

tab1, tab2, tab3 = st.tabs(["Predict sales", "Predict from a CSV file", "About the model"])

# ---------- Tab 1: single prediction ----------
with tab1:
    st.subheader("Enter this month's advertising budget (in Rs. thousand)")
    c1, c2 = st.columns(2)
    with c1:
        tv = st.number_input("TV ads", 0.0, 500.0, 150.0, step=5.0)
        radio = st.number_input("Radio ads", 0.0, 100.0, 25.0, step=1.0)
    with c2:
        social = st.number_input("Social media ads", 0.0, 200.0, 60.0, step=1.0)
        newspaper = st.number_input("Newspaper ads", 0.0, 200.0, 40.0, step=1.0)

    sales = predict(tv, radio, social, newspaper)
    total = tv + radio + social + newspaper

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted sales", f"Rs. {sales:.2f} lakh")
    m2.metric("Total ad budget", f"Rs. {total:,.0f} thousand")
    m3.metric("Typical error (MAE)", f"± Rs. {info['mae']:.2f} lakh")

    # Inputs far outside the training data give unreliable answers
    outside = [LABELS[f] for f, v in zip(FEATURES, [tv, radio, social, newspaper])
               if not info["ranges"][f][0] <= v <= info["ranges"][f][1]]
    if outside:
        st.warning("These values are outside the range the model was trained on, "
                   "so the prediction is less reliable: " + ", ".join(outside))

    st.markdown("**How much sales does each channel bring?** (coefficient × budget)")
    parts = pd.DataFrame({
        "Channel": [LABELS[f] for f in FEATURES],
        "Sales contribution (lakh)": [
            info["coefficients"][f] * v
            for f, v in zip(FEATURES, [tv, radio, social, newspaper])
        ],
    }).set_index("Channel")
    st.bar_chart(parts)
    st.caption(f"Base sales with zero advertising (intercept): Rs. {info['intercept']:.2f} lakh")

# ---------- Tab 2: many predictions from a CSV ----------
with tab2:
    st.subheader("Upload a CSV with the four budget columns")
    st.write("Required columns: " + ", ".join(f"`{f}`" for f in FEATURES))
    sample = pd.DataFrame([[150, 25, 60, 40], [80, 10, 30, 20], [250, 40, 100, 10]],
                          columns=FEATURES)
    st.download_button("Download a sample CSV", sample.to_csv(index=False),
                       "sample_budgets.csv", "text/csv")

    file = st.file_uploader("Choose a CSV file", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("These columns are missing: " + ", ".join(missing))
        else:
            data["predicted_sales"] = model.predict(data[FEATURES].fillna(0)).round(2)
            st.dataframe(data, width="stretch")
            st.download_button("Download predictions", data.to_csv(index=False),
                               "predictions.csv", "text/csv")

# ---------- Tab 3: model details ----------
with tab3:
    st.subheader("Model equation")
    eq = f"sales = {info['intercept']:.3f}"
    for f in FEATURES:
        eq += f" + {info['coefficients'][f]:.4f} × {f}"
    st.code(eq, language="text")

    a, b, c, d = st.columns(4)
    a.metric("R² (test)", f"{info['r2']:.3f}")
    b.metric("Adjusted R²", f"{info['adj_r2']:.3f}")
    c.metric("RMSE", f"{info['rmse']:.2f} lakh")
    d.metric("5-fold CV R²", f"{info['cv_r2']:.3f}")

    table = pd.DataFrame({
        "Coefficient": info["coefficients"],
        "p-value": info["p_values"],
        "VIF": info["vif"],
    })
    table["Significant (p < 0.05)?"] = table["p-value"].apply(lambda p: "Yes" if p < 0.05 else "No")
    table.index = [LABELS[i] for i in table.index]
    st.dataframe(table, width="stretch")
    st.info("Newspaper ads have a high p-value: once TV, radio and social media are known, "
            "newspaper spending adds almost nothing to sales. A business could move that "
            "budget to radio, which brings the most sales per rupee.")
