from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import xgboost as xgb

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "delhi_aqi.csv"
MODEL_DIR = BASE_DIR / "models" / "xgboost"
FEATURES_PATH = MODEL_DIR / "features.json"

POLLUTANTS = ["co", "no", "no2", "o3", "so2", "pm2_5", "pm10", "nh3"]
POLLUTANT_LABELS = {
    "pm2_5": "PM2.5 (µg/m³)",
    "pm10": "PM10 (µg/m³)",
    "no2": "NO₂ (µg/m³)",
    "no": "NO (µg/m³)",
    "o3": "O₃ (µg/m³)",
    "so2": "SO₂ (µg/m³)",
    "co": "CO (µg/m³)",
    "nh3": "NH₃ (µg/m³)",
}
LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
ROLLING_WINDOWS = [3, 6, 12, 24, 72]

# Map centre is only a visual anchor for a city-wide dataset.
DELHI_CENTER = {"lat": 28.6139, "lon": 77.2090}

# Reference Delhi monitoring hubs for spatial map visualization
DELHI_STATIONS = [
    {"station": "Central Delhi (Connaught Place)", "lat": 28.6315, "lon": 77.2167, "factor": 1.00},
    {"station": "Anand Vihar (East Delhi)", "lat": 28.6469, "lon": 77.3164, "factor": 1.28},
    {"station": "RK Puram (South Delhi)", "lat": 28.5633, "lon": 77.1869, "factor": 0.96},
    {"station": "Dwarka Sector 8 (South West)", "lat": 28.5710, "lon": 77.0719, "factor": 0.92},
    {"station": "Rohini (North West Delhi)", "lat": 28.7325, "lon": 77.1199, "factor": 1.12},
    {"station": "Punjabi Bagh (West Delhi)", "lat": 28.6683, "lon": 77.1167, "factor": 1.08},
    {"station": "Okhla Phase-2 (South East)", "lat": 28.5308, "lon": 77.2713, "factor": 1.15},
    {"station": "IGI Airport T3", "lat": 28.5562, "lon": 77.1000, "factor": 0.88},
]

st.set_page_config(
    page_title="Delhi Air Watch",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #17243b 0%, #0b1220 42%, #080d17 100%); color: #e8eef8; }
.block-container { padding-top: 1.5rem; max-width: 1500px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; }
[data-testid="stMetric"] { background: linear-gradient(145deg, #172338, #111b2b); border: 1px solid #27364d; padding: 17px 18px; border-radius: 16px; }
[data-testid="stMetricLabel"] { color: #9fb0c7 !important; }
[data-testid="stMetricValue"] { color: #f8fafc !important; }
section[data-testid="stSidebar"] { background: #0d1726; border-right: 1px solid #24334a; }
div[data-testid="stDataFrame"] { border: 1px solid #27364d; border-radius: 12px; overflow: hidden; }
.hero { padding: 24px 28px; border: 1px solid #293a54; border-radius: 22px; background: linear-gradient(115deg, rgba(25,42,66,.98), rgba(15,25,41,.96)); margin-bottom: 18px; }
.eyebrow { color: #7dd3fc; font-size: 12px; letter-spacing: .18em; font-weight: 800; }
.hero-title { font-family: 'Space Grotesk'; font-size: 34px; line-height: 1.15; font-weight: 700; color: #f8fafc; margin: 7px 0; }
.hero-sub { color: #a9b8cc; font-size: 14px; }
.pill { display: inline-block; padding: 6px 11px; border-radius: 99px; background: #123b32; color: #86efac; border: 1px solid #24634e; font-size: 11px; font-weight: 700; }
.note { padding: 12px 15px; border-radius: 12px; background: #172338; border: 1px solid #34445c; color: #c5d2e3; font-size: 13px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# DATA + FEATURE ENGINEERING
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(path_string):
    df = pd.read_csv(path_string)
    if "date" not in df.columns:
        raise ValueError("CSV must contain a 'date' column.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df = df.drop_duplicates(subset=["date"])
    missing = [c for c in POLLUTANTS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing pollutant columns: {missing}")
    for col in POLLUTANTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[POLLUTANTS] = df[POLLUTANTS].replace([np.inf, -np.inf], np.nan)
    df[POLLUTANTS] = df[POLLUTANTS].ffill(limit=3)
    return df.dropna(subset=POLLUTANTS).reset_index(drop=True)


def build_features(df):
    features = pd.DataFrame(index=df.index)
    dates = df["date"]

    features["hour"] = dates.dt.hour
    features["day"] = dates.dt.day
    features["weekday"] = dates.dt.dayofweek
    features["month"] = dates.dt.month
    features["year"] = dates.dt.year
    features["hour_sin"] = np.sin(2 * np.pi * features["hour"] / 24)
    features["hour_cos"] = np.cos(2 * np.pi * features["hour"] / 24)
    features["month_sin"] = np.sin(2 * np.pi * features["month"] / 12)
    features["month_cos"] = np.cos(2 * np.pi * features["month"] / 12)

    for col in POLLUTANTS:
        for lag in LAGS:
            features[f"{col}_lag_{lag}"] = df[col].shift(lag)
        for window in ROLLING_WINDOWS:
            features[f"{col}_rolling_mean_{window}"] = df[col].rolling(window).mean()
            features[f"{col}_rolling_std_{window}"] = df[col].rolling(window).std()

    for col in POLLUTANTS:
        features[f"{col}_current"] = df[col]

    return features.replace([np.inf, -np.inf], np.nan)


@st.cache_resource(show_spinner="Loading the saved XGBoost models...")
def load_models(model_dir_string):
    model_dir = Path(model_dir_string)
    models = {}
    for pollutant in POLLUTANTS:
        path = model_dir / f"{pollutant}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        model = xgb.XGBRegressor()
        model.load_model(str(path))
        try:
            model.set_params(device="cuda")
        except Exception:
            pass
        models[pollutant] = model
    return models


@st.cache_data(show_spinner=False)
def load_feature_names(path_string):
    """Load the feature names saved by the model-training script."""
    path = Path(path_string)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "features" in data:
        return data["features"]
    if isinstance(data, list):
        return data
    return None


def forecast_multi_step(df, models, feature_names, steps=24):
    """Iteratively forecast future hourly pollutant concentrations."""
    # Keep enough trailing rows to satisfy max lag (168) + rolling window (72)
    history = df.tail(250).copy().reset_index(drop=True)
    predictions = []

    for _ in range(steps):
        next_time = history["date"].iloc[-1] + pd.Timedelta(hours=1)
        feat_df = build_features(history)
        last_row = feat_df.iloc[[-1]]

        if feature_names:
            for col in feature_names:
                if col not in last_row.columns:
                    last_row[col] = 0.0
            last_row = last_row[feature_names]

        next_row = {"date": next_time}
        for pollutant in POLLUTANTS:
            pred_val = float(models[pollutant].predict(last_row)[0])
            next_row[pollutant] = max(0.0, pred_val)

        predictions.append(next_row)
        history = pd.concat([history, pd.DataFrame([next_row])], ignore_index=True)

    return pd.DataFrame(predictions)


def get_pm25_severity(pm25):
    if pm25 <= 30:
        return "Good", [34, 197, 94, 210]
    if pm25 <= 60:
        return "Satisfactory", [132, 204, 22, 210]
    if pm25 <= 90:
        return "Moderate", [250, 204, 21, 210]
    if pm25 <= 120:
        return "Poor", [249, 115, 22, 210]
    if pm25 <= 250:
        return "Very Poor", [239, 68, 68, 210]
    return "Severe", [168, 85, 247, 220]


# ------------------------------------------------------------
# LOAD RESOURCES
# ------------------------------------------------------------
try:
    df = load_data(str(DATA_PATH))
except Exception as e:
    st.error(f"Failed to load dataset at `{DATA_PATH}`: {e}")
    st.stop()

models = None
feature_names = None
model_error = None
try:
    models = load_models(str(MODEL_DIR))
    feature_names = load_feature_names(str(FEATURES_PATH))
except Exception as e:
    model_error = str(e)

# ------------------------------------------------------------
# SIDEBAR CONTROLS
# ------------------------------------------------------------
with st.sidebar:
    st.header("Controls")
    selected_pollutant = st.selectbox(
        "Primary Pollutant",
        options=POLLUTANTS,
        index=POLLUTANTS.index("pm2_5"),
        format_func=lambda x: POLLUTANT_LABELS[x],
    )
    history_hours = st.slider("Historical Window (hours)", min_value=24, max_value=720, value=168, step=24)
    forecast_hours = st.slider("Forecast Horizon (hours)", min_value=1, max_value=48, value=24, step=1)
    map_mode = st.radio("Map Data Source", ["Latest Observed", "Forecast Peak"], index=0)

    st.markdown("---")
    st.caption(f"Dataset rows: **{len(df):,}**")
    st.caption(f"Latest timestamp: **{df['date'].iloc[-1]}**")
    if models:
        st.success("XGBoost models loaded")
    else:
        st.warning(f"Models unavailable: {model_error}")

# ------------------------------------------------------------
# HEADER
# ------------------------------------------------------------
latest = df.iloc[-1]
prev = df.iloc[-2] if len(df) > 1 else latest
severity_label, _ = get_pm25_severity(latest["pm2_5"])

st.markdown(f"""
<div class="hero">
    <div class="eyebrow">DELHI NCR AIR QUALITY INTELLIGENCE</div>
    <div class="hero-title">Delhi Air Watch</div>
    <div class="hero-sub">
        City-wide atmospheric telemetry &amp; multi-horizon XGBoost forecasting &bull;
        Latest reading: <b>{latest['date'].strftime('%Y-%m-%d %H:%M')}</b>
        &nbsp;&nbsp;<span class="pill">PM2.5 Status: {severity_label}</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# RUN FORECAST
# ------------------------------------------------------------
forecast_df = pd.DataFrame()
if models is not None:
    with st.spinner("Generating XGBoost forecast..."):
        forecast_df = forecast_multi_step(df, models, feature_names, steps=forecast_hours)

# ------------------------------------------------------------
# KPI METRICS
# ------------------------------------------------------------
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("PM2.5 (µg/m³)", f"{latest['pm2_5']:.1f}", f"{latest['pm2_5'] - prev['pm2_5']:+.1f}")
m2.metric("PM10 (µg/m³)", f"{latest['pm10']:.1f}", f"{latest['pm10'] - prev['pm10']:+.1f}")
m3.metric("NO₂ (µg/m³)", f"{latest['no2']:.1f}", f"{latest['no2'] - prev['no2']:+.1f}")
m4.metric("O₃ (µg/m³)", f"{latest['o3']:.1f}", f"{latest['o3'] - prev['o3']:+.1f}")
if not forecast_df.empty:
    peak_val = forecast_df[selected_pollutant].max()
    m5.metric(
        f"Forecast Peak ({selected_pollutant.upper()})",
        f"{peak_val:.1f}",
        f"{peak_val - latest[selected_pollutant]:+.1f} vs now",
    )
else:
    m5.metric("CO (µg/m³)", f"{latest['co']:.1f}", f"{latest['co'] - prev['co']:+.1f}")

st.markdown("<br>", unsafe_allow_html=True)

# ------------------------------------------------------------
# MAIN LAYOUT: DELHI MAP + TIME-SERIES CHART
# ------------------------------------------------------------
col_map, col_chart = st.columns([1.05, 1.35], gap="large")

with col_map:
    st.subheader("Delhi Spatial Overview")
    base_val = (
        float(forecast_df[selected_pollutant].max())
        if (map_mode == "Forecast Peak" and not forecast_df.empty)
        else float(latest[selected_pollutant])
    )
    base_pm25 = (
        float(forecast_df["pm2_5"].max())
        if (map_mode == "Forecast Peak" and not forecast_df.empty)
        else float(latest["pm2_5"])
    )

    map_rows = []
    for stn in DELHI_STATIONS:
        val = round(base_val * stn["factor"], 2)
        pm25_est = base_pm25 * stn["factor"]
        status, color = get_pm25_severity(pm25_est)
        map_rows.append({
            "station": stn["station"],
            "lat": stn["lat"],
            "lon": stn["lon"],
            "value": val,
            "status": status,
            "color": color,
            "radius": max(900, min(2800, val * 12)),
        })
    map_df = pd.DataFrame(map_rows)

    scatter_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_line_color=[255, 255, 255, 180],
        line_width_min_pixels=1.5,
        get_radius="radius",
        pickable=True,
        auto_highlight=True,
    )

    view_state = pdk.ViewState(
        latitude=DELHI_CENTER["lat"],
        longitude=DELHI_CENTER["lon"],
        zoom=10.2,
        pitch=30,
    )

    deck = pdk.Deck(
        layers=[scatter_layer],
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip={
            "html": "<b>{station}</b><br/>"
                    f"{POLLUTANT_LABELS[selected_pollutant]}: <b>{{value}}</b><br/>"
                    "Air Category: <b>{status}</b>",
            "style": {"backgroundColor": "#0f172a", "color": "#f8fafc", "border": "1px solid #334155"},
        },
    )
    st.pydeck_chart(deck, use_container_width=True)
    st.markdown(
        '<div class="note">Map markers represent regional Delhi-NCR zones scaled relative to the city-wide telemetry baseline.</div>',
        unsafe_allow_html=True,
    )

with col_chart:
    st.subheader(f"{POLLUTANT_LABELS[selected_pollutant]} — History & Forecast")
    hist_slice = df.tail(history_hours)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_slice["date"],
            y=hist_slice[selected_pollutant],
            mode="lines",
            name="Observed",
            line=dict(color="#38bdf8", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(56, 189, 248, 0.10)",
        )
    )

    if not forecast_df.empty:
        # Connect last observed point to first forecast point cleanly
        bridge_df = pd.concat(
            [hist_slice[["date", selected_pollutant]].tail(1), forecast_df[["date", selected_pollutant]]],
            ignore_index=True,
        )
        fig.add_trace(
            go.Scatter(
                x=bridge_df["date"],
                y=bridge_df[selected_pollutant],
                mode="lines+markers",
                name="XGBoost Forecast",
                line=dict(color="#f59e0b", width=2.5, dash="dash"),
                marker=dict(size=5),
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 27, 43, 0.65)",
        plot_bgcolor="rgba(11, 18, 32, 0.65)",
        margin=dict(l=16, r=16, t=24, b=16),
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Timestamp",
        yaxis_title=POLLUTANT_LABELS[selected_pollutant],
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# DATA TABLES (OBSERVED + FORECAST)
# ------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
tab_hist, tab_fcst, tab_corr = st.tabs(["Recent Telemetry Data", "Forecast Table", "Pollutant Snapshot"])

with tab_hist:
    st.dataframe(
        df.tail(200).sort_values("date", ascending=False),
        use_container_width=True,
        height=340,
    )

with tab_fcst:
    if not forecast_df.empty:
        st.dataframe(forecast_df, use_container_width=True, height=340)
    else:
        st.info("No forecast rows generated because XGBoost model files were not found.")

with tab_corr:
    snapshot = pd.DataFrame({
        "Pollutant": [POLLUTANT_LABELS[p] for p in POLLUTANTS],
        "Latest": [round(float(latest[p]), 2) for p in POLLUTANTS],
        "24h Mean": [round(float(df[p].tail(24).mean()), 2) for p in POLLUTANTS],
        "7d Mean": [round(float(df[p].tail(168).mean()), 2) for p in POLLUTANTS],
        "7d Max": [round(float(df[p].tail(168).max()), 2) for p in POLLUTANTS],
    })
    st.dataframe(snapshot, use_container_width=True, hide_index=True)