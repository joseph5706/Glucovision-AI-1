import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
)

BASE_DIR = Path(__file__).parent
LOW = 70.0
HIGH = 180.0
HORIZONS = {"30 minutes": 30, "60 minutes": 60}
REQUIRED_HELP = "Upload a CSV with timestamp and glucose readings. Five-minute CGM intervals are assumed by default."

st.set_page_config(
    page_title="GlucoVision AI | Diabetes Insights",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# External stylesheet is kept separate so the visual system can be edited without
# touching the forecasting logic.
css = (BASE_DIR / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def make_demo_data(n=900, seed=7):
    rng = np.random.default_rng(seed)
    t = pd.date_range(end=pd.Timestamp.now().floor("5min"), periods=n, freq="5min")
    hour = t.hour.to_numpy() + t.minute.to_numpy() / 60
    daily = 112 + 24 * np.sin(2 * np.pi * (hour - 6) / 24)
    meal = np.zeros(n)
    for idx in range(40, n, 72):
        meal[idx:min(idx + 18, n)] += np.linspace(0, 55, min(18, n - idx))
        if idx + 18 < n:
            meal[idx + 18:min(idx + 48, n)] += np.linspace(55, 0, min(30, n - idx - 18))
    noise = rng.normal(0, 5, n)
    glucose = np.clip(
        daily + meal + noise + np.cumsum(rng.normal(0, 0.45, n)), 52, 260
    )
    carbs = np.zeros(n)
    insulin = np.zeros(n)
    for idx in range(40, n, 72):
        carbs[idx] = rng.uniform(25, 65)
        insulin[idx + 1:min(idx + 5, n)] = rng.uniform(0.5, 1.8)
    return pd.DataFrame(
        {"timestamp": t, "glucose": glucose.round(1), "insulin": insulin, "carbs": carbs}
    )


def prepare_data(df, time_col, glucose_col, insulin_col, carbs_col, interval=5):
    out = pd.DataFrame()
    if time_col:
        out["timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
    else:
        out["timestamp"] = pd.Series(np.arange(len(df)), dtype="int64")
    out["glucose"] = pd.to_numeric(df[glucose_col], errors="coerce")
    out["insulin"] = (
        pd.to_numeric(df[insulin_col], errors="coerce").fillna(0)
        if insulin_col else 0.0
    )
    out["carbs"] = (
        pd.to_numeric(df[carbs_col], errors="coerce").fillna(0)
        if carbs_col else 0.0
    )
    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["glucose"]).reset_index(drop=True)
    if time_col:
        out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
        out = out.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    out["insulin"] = pd.to_numeric(out["insulin"], errors="coerce").fillna(0.0)
    out["carbs"] = pd.to_numeric(out["carbs"], errors="coerce").fillna(0.0)
    return out


def feature_frame(raw, interval=5):
    x = pd.DataFrame(index=raw.index)
    g = raw["glucose"].astype(float)
    for lag in [0, 1, 2, 3, 6, 9, 12]:
        x[f"glucose_lag_{lag}"] = g.shift(lag) if lag else g
    x["glucose_mean_3"] = g.rolling(3).mean()
    x["glucose_mean_6"] = g.rolling(6).mean()
    x["glucose_std_6"] = g.rolling(6).std().fillna(0)
    insulin = pd.Series(raw["insulin"], index=raw.index).astype(float)
    carbs = pd.Series(raw["carbs"], index=raw.index).astype(float)
    x["insulin_recent_30m"] = insulin.rolling(max(1, int(30 / interval))).sum()
    x["insulin_recent_60m"] = insulin.rolling(max(1, int(60 / interval))).sum()
    x["carbs_recent_30m"] = carbs.rolling(max(1, int(30 / interval))).sum()
    x["carbs_recent_60m"] = carbs.rolling(max(1, int(60 / interval))).sum()
    if "timestamp" in raw and pd.api.types.is_datetime64_any_dtype(raw["timestamp"]):
        mins = raw["timestamp"].dt.hour * 60 + raw["timestamp"].dt.minute
    else:
        mins = pd.Series(np.arange(len(raw)) * interval, index=raw.index) % 1440
    x["time_sin"] = np.sin(2 * np.pi * mins / 1440)
    x["time_cos"] = np.cos(2 * np.pi * mins / 1440)
    return x.replace([np.inf, -np.inf], np.nan)


def make_model(name):
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=180, max_depth=10, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )
    if name == "Extra Trees":
        return ExtraTreesRegressor(
            n_estimators=180, max_depth=10, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )
    return HistGradientBoostingRegressor(
        max_iter=160, learning_rate=0.06, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42
    )


def classify(value):
    if value < LOW:
        return "Predicted low", "low", "Below 70 mg/dL"
    if value > HIGH:
        return "Predicted high", "high", "Above 180 mg/dL"
    return "Within reference band", "normal", "70–180 mg/dL"


def train_for_horizon(raw, horizon_minutes, interval, model_name):
    steps = max(1, int(round(float(horizon_minutes) / float(interval))))
    feats = feature_frame(raw, interval)
    target = raw["glucose"].shift(-steps)
    dataset = feats.join(target.rename("target")).replace([np.inf, -np.inf], np.nan).dropna()
    if len(dataset) < 40:
        raise ValueError(
            f"Only {len(dataset)} usable training rows remain for a {horizon_minutes}-minute "
            "forecast. Check the CSV columns and sampling interval; more CGM readings may be needed."
        )
    X, y = dataset.drop(columns="target"), dataset["target"]
    split = int(len(dataset) * 0.8)
    split = min(max(split, 1), len(dataset) - 5)
    model = make_model(model_name)
    model.fit(X.iloc[:split], y.iloc[:split])
    pred_test = model.predict(X.iloc[split:])
    actual_test = y.iloc[split:]
    rmse = float(np.sqrt(mean_squared_error(actual_test, pred_test)))
    mae = float(mean_absolute_error(actual_test, pred_test))
    model.fit(X, y)
    latest = feats.iloc[[-1]].replace([np.inf, -np.inf], np.nan)
    if latest.isna().any().any():
        raise ValueError("The latest CGM row has incomplete forecast features. Check recent glucose readings.")
    forecast = float(model.predict(latest)[0])
    return model, forecast, rmse, mae, actual_test, pred_test, list(X.columns)


def safe_importance(model, features):
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "feature_importances"):
        vals = model.feature_importances
    else:
        return None
    return pd.DataFrame({"Feature": features, "Importance": vals}).sort_values(
        "Importance", ascending=False
    )


def render_dashboard(data):
    template = (BASE_DIR / "index.html").read_text(encoding="utf-8")
    js = (BASE_DIR / "script.js").read_text(encoding="utf-8")
    css = (BASE_DIR / "style.css").read_text(encoding="utf-8")
    payload = json.dumps(data, default=str).replace("</", "<\\/")
    html = template.replace("__CSS__", css).replace("__UPDATED__", data.get("updated", "")).replace("__DASHBOARD_DATA__", payload)
    html = html.replace("__APP_SCRIPT__", js)
    components.html(html, height=1600, scrolling=False)


with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><div class="brand-mark">GV</div>'
        '<div><div class="brand-name">GlucoVision</div><div class="brand-sub">AI HEALTH INSIGHTS</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("### Workspace")
    source = st.radio("Data source", ["Use sample dataset", "Upload my CSV"], label_visibility="collapsed")
    interval = st.selectbox(
        "CGM sampling interval", [5, 10, 15], index=0,
        help="The sample project describes CGM readings approximately every 5 minutes."
    )
    model_name = st.selectbox(
        "Forecasting model",
        ["Gradient Boosting", "Random Forest", "Extra Trees"],
    )
    st.markdown("---")
    st.markdown("### Reference thresholds")
    st.metric("Low threshold", "70 mg/dL")
    st.metric("High threshold", "180 mg/dL")
    st.caption("Thresholds follow the project synopsis.")
    st.markdown("---")
    st.caption("VVIT · AI & ML Research Prototype")


st.markdown(
    '<div class="topline"><div><div class="eyebrow">PERSONAL HEALTH ANALYTICS</div>'
    '<h1 class="page-title">Your glucose, in focus.</h1>'
    '<p class="page-subtitle">A clearer view of glucose patterns, model forecasts and research insights.</p></div>'
    '<div class="top-pill"><span class="live-dot"></span> MODEL WORKSPACE</div></div>',
    unsafe_allow_html=True,
)
st.warning(
    "Research prototype only — not a medical device. Predictions and alerts must not be used to make "
    "insulin, food, or treatment decisions. Follow your clinician's care plan and prescribed monitoring method."
)

if source == "Use sample dataset":
    raw_file = make_demo_data()
    st.caption("DEMO MODE · Generated sample data, not a real patient's CGM record.")
else:
    uploaded = st.file_uploader("Upload CGM CSV", type=["csv"])
    if uploaded is None:
        st.info(REQUIRED_HELP)
        st.stop()
    try:
        raw_file = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()

if source == "Use sample dataset":
    time_col, glucose_col, insulin_col, carbs_col = "timestamp", "glucose", "insulin", "carbs"
else:
    cols = list(raw_file.columns)
    st.markdown("### Map your CSV columns")
    c1, c2 = st.columns(2)
    with c1:
        time_col = st.selectbox("Timestamp column", ["(no timestamp)"] + cols)
        glucose_guess = next((c for c in cols if "gluc" in c.lower() or c.lower() == "bg"), cols[0])
        glucose_col = st.selectbox("Glucose column (mg/dL)", cols, index=cols.index(glucose_guess))
    with c2:
        insulin_guess = next((c for c in cols if "insulin" in c.lower()), "(not available)")
        carbs_guess = next((c for c in cols if any(k in c.lower() for k in ["carb", "meal"])), "(not available)")
        insulin_col = st.selectbox(
            "Insulin column (optional)", ["(not available)"] + cols,
            index=(cols.index(insulin_guess) + 1 if insulin_guess != "(not available)" else 0)
        )
        carbs_col = st.selectbox(
            "Carbohydrate column (optional)", ["(not available)"] + cols,
            index=(cols.index(carbs_guess) + 1 if carbs_guess != "(not available)" else 0)
        )
    time_col = None if time_col == "(no timestamp)" else time_col
    insulin_col = None if insulin_col == "(not available)" else insulin_col
    carbs_col = None if carbs_col == "(not available)" else carbs_col

try:
    raw = prepare_data(raw_file, time_col, glucose_col, insulin_col, carbs_col, interval)
except Exception as exc:
    st.error(f"Data preparation failed: {exc}")
    st.stop()

if len(raw) < 80:
    st.error(f"Only {len(raw)} valid rows found. Please provide at least 80 readings for this prototype.")
    st.stop()
if raw["glucose"].nunique() < 2:
    st.error("The selected glucose column contains no useful variation. Please map the correct glucose column.")
    st.stop()
if (raw["glucose"] < 20).any() or (raw["glucose"] > 600).any():
    st.warning("Some glucose values are outside the expected 20–600 mg/dL sanity range. Verify the CSV units and column mapping.")

latest_glucose = float(raw["glucose"].iloc[-1])
status, status_key, status_detail = classify(latest_glucose)

range_options = {
    "All readings": (float("-inf"), float("inf")),
    "Below 70 mg/dL": (float("-inf"), 70.0),
    "70–99 mg/dL": (70.0, 100.0),
    "100–139 mg/dL": (100.0, 140.0),
    "140–180 mg/dL": (140.0, 181.0),
    "Above 180 mg/dL": (181.0, float("inf")),
    "Custom range": None,
}
st.markdown("### Explore glucose ranges")
selected_range = st.selectbox("Select glucose range (mg/dL)", list(range_options), key="glucose_range_selector")
if selected_range == "Custom range":
    custom_low, custom_high = st.slider(
        "Custom glucose range", min_value=40, max_value=300, value=(70, 180), step=1
    )
    low_bound, high_bound = float(custom_low), float(custom_high)
else:
    low_bound, high_bound = range_options[selected_range]

if np.isinf(low_bound) and np.isinf(high_bound):
    in_range = raw["glucose"]
elif np.isinf(low_bound):
    in_range = raw.loc[raw["glucose"] < high_bound, "glucose"]
elif np.isinf(high_bound):
    in_range = raw.loc[raw["glucose"] >= low_bound, "glucose"]
else:
    in_range = raw.loc[
        (raw["glucose"] >= low_bound) & (raw["glucose"] <= high_bound), "glucose"
    ]

range_count = int(len(in_range))
range_percent = (range_count / len(raw) * 100) if len(raw) else 0.0

results = {}
try:
    for label, minutes in HORIZONS.items():
        results[label] = train_for_horizon(raw, minutes, interval, model_name)
except Exception as exc:
    st.error(f"Forecast could not be generated: {type(exc).__name__}: {exc}")
    st.info(
        "Check that the selected glucose column contains numeric mg/dL values, the timestamp column "
        "is mapped correctly, and the CGM interval matches the CSV."
    )
    st.stop()

forecast30 = results["30 minutes"][1]
forecast60 = results["60 minutes"][1]
mean_glucose = float(raw["glucose"].mean())
estimated_gmi = 3.31 + 0.02392 * mean_glucose
in_target = float(((raw["glucose"] >= LOW) & (raw["glucose"] <= HIGH)).mean() * 100)

trend_data = {
    "labels": [str(x) for x in raw.tail(180)["timestamp"].tolist()],
    "values": [round(float(x), 1) for x in raw.tail(180)["glucose"].tolist()],
}
importance = safe_importance(results["60 minutes"][0], results["60 minutes"][6])
feature_data = []
if importance is not None:
    feature_data = [
        {"label": str(row["Feature"]).replace("_", " "), "value": round(float(row["Importance"]), 5)}
        for _, row in importance.head(8).iterrows()
    ]

metrics = []
for label in HORIZONS:
    _, _, rmse, mae, actual, pred, _ = results[label]
    actual_lowhigh = ((actual.to_numpy() < LOW) | (actual.to_numpy() > HIGH)).astype(int)
    pred_lowhigh = ((pred < LOW) | (pred > HIGH)).astype(int)
    metrics.append({
        "Forecast horizon": label,
        "RMSE (mg/dL)": round(rmse, 2),
        "MAE (mg/dL)": round(mae, 2),
        "Alert precision": round(precision_score(actual_lowhigh, pred_lowhigh, zero_division=0), 3),
        "Alert sensitivity": round(recall_score(actual_lowhigh, pred_lowhigh, zero_division=0), 3),
        "Alert F1": round(f1_score(actual_lowhigh, pred_lowhigh, zero_division=0), 3),
    })

dashboard_data = {
    "latest": round(latest_glucose, 1),
    "status": status,
    "statusKey": status_key,
    "mean": round(mean_glucose, 1),
    "timeInRange": round(in_target, 1),
    "rangeCount": range_count,
    "rangePercent": round(range_percent, 1),
    "rangeName": selected_range,
    "forecast30": round(forecast30, 1),
    "forecast60": round(forecast60, 1),
    "forecast30Status": classify(forecast30)[0],
    "forecast60Status": classify(forecast60)[0],
    "rmse30": round(results["30 minutes"][2], 2),
    "mae30": round(results["30 minutes"][3], 2),
    "rmse60": round(results["60 minutes"][2], 2),
    "mae60": round(results["60 minutes"][3], 2),
    "gmi": round(estimated_gmi, 2),
    "count": len(raw),
    "model": model_name,
    "interval": interval,
    "updated": datetime.now().strftime("%I:%M %p"),
    "trend": trend_data,
    "features": feature_data,
    "metrics": metrics,
}
render_dashboard(dashboard_data)

st.markdown("### Model evaluation")
st.dataframe(pd.DataFrame(metrics), use_container_width=True, hide_index=True)
st.caption(
    "Evaluation uses a chronological 80/20 split. Alert precision, sensitivity and F1 classify "
    "predicted values outside the 70–180 mg/dL reference band."
)

with st.expander("View recent CGM records"):
    st.dataframe(raw.tail(30), use_container_width=True, hide_index=True)

with st.expander("About this project"):
    st.markdown("""
    **Project:** Interpretable TCN for Glucose Forecasting and Hypo-/Hyperglycemia Detection in Type 1 Diabetes.

    **Project inputs:** CGM glucose, insulin, carbohydrates and time-of-day features.

    **Project objectives:** Forecast glucose 30 and 60 minutes ahead, detect predicted hypo-/hyperglycemia,
    compare models and explain predictions.

    **Dataset direction:** OhioT1DM. Access to the research dataset requires its data-use agreement.
    This prototype accepts a user-provided CSV and does not bundle patient data.

    **Prototype distinction:** This deployable demonstration uses scikit-learn tree-based regressors.
    It is not yet the final TCN/GRU/CNN-GRU/XGBoost benchmark described in the synopsis.
    """)

st.markdown(
    '<div class="footer-note">GLUCOVISION AI · VVIT · DEPARTMENT OF ARTIFICIAL INTELLIGENCE & MACHINE LEARNING'
    '<br><span>Academic research prototype · Not for clinical decision-making</span></div>',
    unsafe_allow_html=True,
)
