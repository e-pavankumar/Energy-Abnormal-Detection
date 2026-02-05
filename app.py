import os
import logging
from datetime import datetime, timezone
from pathlib import Path
from collections import deque

import streamlit as st
import torch
import pickle
import numpy as np
import pandas as pd

from src.data_loader import SmartMeterDataLoader
from src.feature_engineering import FeatureEngineer
from src.lstm_model import LSTMAutoencoder

def _env_int(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default

SEQ_LEN = _env_int("SEQ_LEN", 4)
PERSIST = _env_int("PERSIST", 3)
CALIBRATION_WINDOWS = _env_int("CALIBRATION_WINDOWS", 144)
CTX_MIN_CALIBRATION = _env_int("CTX_MIN_CALIBRATION", 50)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "src" / "models" / "lstm_autoencoder.pt")))
SCALER_PATH = Path(os.getenv("SCALER_PATH", str(BASE_DIR / "src" / "models" / "scaler.pkl")))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("abnormal_app")


st.set_page_config(
    page_title="Energy Abnormal Behavior Dashboard",
    layout="wide"
)

st.title("Energy Abnormal Behavior Dashboard")

@st.cache_resource
def load_model_and_scaler():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

    model = LSTMAutoencoder(8)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    return model, scaler

try:
    model, scaler = load_model_and_scaler()
    engineer = FeatureEngineer()
except Exception as exc:
    logger.exception("Failed to load model/scaler")
    st.error(f"Failed to load model or scaler: {exc}")
    st.stop()

FEATURE_NAMES = [
    "power_mean", "power_std", "power_max",
    "voltage_mean", "voltage_std",
    "current_mean",
    "pf_mean", "pf_std",
]

# ======================================================
# FILE UPLOAD
# ======================================================
uploaded_file = st.sidebar.file_uploader(
    "Upload 5-sec Smart Meter CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload a CSV file to start analysis")
    st.stop()
else:
    st.sidebar.caption(f"File: {uploaded_file.name} ({uploaded_file.size} bytes)")

# ======================================================
# HELPERS
# ======================================================

def get_season(month):
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5, 6]:
        return "Summer"
    else:
        return "Monsoon"


def get_day_part(hour):
    if 5 <= hour < 11:
        return "Morning"
    elif 11 <= hour < 17:
        return "Afternoon"
    elif 17 <= hour < 22:
        return "Evening"
    else:
        return "Night"


def update_stats(stats, features):
    stats["count"] += 1
    for i, x in enumerate(features):
        delta = x - stats["mean"][i]
        stats["mean"][i] += delta / stats["count"]
        stats["m2"][i] += delta * (x - stats["mean"][i])


def top_feature_z(stats, features):
    if stats["count"] < 2:
        return "n/a", 0.0
    best_i, best_z = 0, 0.0
    for i, x in enumerate(features):
        var = stats["m2"][i] / max(stats["count"] - 1, 1)
        std = float(np.sqrt(var))
        z = 0.0 if std == 0 else abs((x - stats["mean"][i]) / std)
        if z > best_z:
            best_i, best_z = i, z
    return FEATURE_NAMES[best_i], float(best_z)

# ======================================================
# RUN INFERENCE ONCE
# ======================================================
@st.cache_data
def run_detection(file):
    loader = SmartMeterDataLoader(file)

    seq_buf = deque(maxlen=SEQ_LEN)
    calibration_errors = []
    calibration_errors_by_ctx = {}
    score_buf_by_ctx = {}
    thresholds_by_ctx = {}
    feature_stats = {"count": 0, "mean": [0.0] * 8, "m2": [0.0] * 8}

    threshold = None
    rows = []

    for buffer in loader.generate_10min_buffers():
        ts = buffer[-1]["timestamp"]

        features = engineer.extract(buffer)
        update_stats(feature_stats, features)
        top_feat, top_z = top_feature_z(feature_stats, features)
        features_scaled = scaler.transform([features])[0]

        seq_buf.append(features_scaled)
        if len(seq_buf) < SEQ_LEN:
            continue

        x = torch.tensor([seq_buf], dtype=torch.float32)
        with torch.no_grad():
            recon = model(x)
            score = torch.mean((x - recon) ** 2).item()

        # Calibration phase
        if threshold is None:
            calibration_errors.append(score)
            status = "CALIBRATING"
            threshold_used = None

            if len(calibration_errors) >= CALIBRATION_WINDOWS:
                mu = np.mean(calibration_errors)
                sigma = np.std(calibration_errors)
                threshold = mu + 3 * sigma
        else:
            ctx = (get_season(ts.month), get_day_part(ts.hour))
            score_buf = score_buf_by_ctx.setdefault(ctx, deque(maxlen=PERSIST))
            score_buf.append(score)
            ctx_threshold = thresholds_by_ctx.get(ctx, threshold)
            threshold_used = ctx_threshold
            if len(score_buf) == PERSIST and all(s > ctx_threshold for s in score_buf):
                status = "ABNORMAL"
            else:
                status = "NORMAL"

            if ctx not in thresholds_by_ctx:
                ctx_errors = calibration_errors_by_ctx.setdefault(ctx, [])
                ctx_errors.append(score)
                if len(ctx_errors) >= CTX_MIN_CALIBRATION:
                    mu = np.mean(ctx_errors)
                    sigma = np.std(ctx_errors)
                    thresholds_by_ctx[ctx] = mu + 3 * sigma

        rows.append({
            "timestamp": ts,
            "season": get_season(ts.month),
            "month": ts.strftime("%B"),
            "date": ts.date(),
            "hour": ts.hour,
            "day_part": get_day_part(ts.hour),
            "score": score,
            "threshold": threshold,
            "threshold_used": threshold_used,
            "status": status,
            "top_feature": top_feat,
            "top_feature_z": top_z
        })

    return pd.DataFrame(rows), threshold

try:
    with st.spinner("Running abnormal behavior detection..."):
        df, GLOBAL_THRESHOLD = run_detection(uploaded_file)
except Exception as exc:
    logger.exception("Detection failed")
    st.error(f"Detection failed: {exc}")
    st.stop()

if df.empty:
    st.error("No valid windows generated. Check your input data and filters.")
    st.stop()

# ======================================================
# SIDEBAR FILTERS
# ======================================================
st.sidebar.header("Filters")

season_option = st.sidebar.selectbox(
    "Select Season",
    ["All", "Winter", "Summer", "Monsoon"]
)

if season_option == "All":
    season_df = df.copy()
    available_months = sorted(season_df["month"].unique())
else:
    season_df = df[df["season"] == season_option]
    available_months = sorted(season_df["month"].unique())

month_option = st.sidebar.selectbox(
    "Select Month",
    ["All"] + available_months
)

if month_option == "All":
    filtered_df = season_df.copy()
else:
    filtered_df = season_df[season_df["month"] == month_option]

with st.sidebar.expander("Health"):
    st.write(f"Rows: {len(df)}")
    st.write(f"Abnormal rate: {float((df['status'] == 'ABNORMAL').mean()):.2%}")
    st.write(f"Avg score: {float(df['score'].mean()):.4f}")
    st.write(f"Model path: {MODEL_PATH}")
    st.write(f"Scaler path: {SCALER_PATH}")
    st.write(f"Loaded at (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}")

# ======================================================
# DETECTION SUMMARY
# ======================================================
st.subheader("Detection Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Windows", len(filtered_df))
c2.metric("Normal", int((filtered_df["status"] == "NORMAL").sum()))
c3.metric("Abnormal", int((filtered_df["status"] == "ABNORMAL").sum()))
c4.metric("Threshold", "Calibrating" if GLOBAL_THRESHOLD is None else f"{GLOBAL_THRESHOLD:.4f}")

st.divider()

# ======================================================
# SCORE + THRESHOLD PLOT
# ======================================================
st.subheader("Reconstruction Error vs Threshold")

plot_df = filtered_df.copy()
plot_df = plot_df[plot_df["status"] != "CALIBRATING"]

if not plot_df.empty and GLOBAL_THRESHOLD is not None:
    chart_df = plot_df.set_index("timestamp")[["score", "threshold_used"]]
    chart_df = chart_df.rename(columns={"threshold_used": "Threshold"})

    st.line_chart(chart_df, height=350)
else:
    st.info("Threshold not ready yet (calibrating).")

st.divider()

# ======================================================
# DAY-WISE SUMMARY
# ======================================================
st.subheader("Day-wise Summary")

days = sorted(filtered_df["date"].unique())

selected_day = st.radio(
    "Select a Day",
    days,
    horizontal=True
)

day_df = filtered_df[filtered_df["date"] == selected_day]

# ======================================================
# DAY PART SUMMARY
# ======================================================
st.subheader(f"Day Parts - {selected_day}")

cols = st.columns(4)
for idx, part in enumerate(["Morning", "Afternoon", "Evening", "Night"]):
    part_df = day_df[day_df["day_part"] == part]
    with cols[idx]:
        st.markdown(f"### {part}")
        st.metric("Total", len(part_df))
        st.metric("Normal", int((part_df["status"] == "NORMAL").sum()))
        st.metric("Abnormal", int((part_df["status"] == "ABNORMAL").sum()))

st.divider()

# ======================================================
# FULL DATA TABLE
# ======================================================
st.subheader("Detailed Records (All Windows)")

st.dataframe(
    filtered_df.sort_values("timestamp"),
    use_container_width=True,
    height=450
)