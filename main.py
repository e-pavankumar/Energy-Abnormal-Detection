import os
import logging
import torch
import pickle
import numpy as np
from collections import deque
from pathlib import Path

from src.data_loader import SmartMeterDataLoader
from src.feature_engineering import FeatureEngineer
from src.lstm_model import LSTMAutoencoder

# ---------------- CONFIG ----------------

def _env_int(name, default):
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default

SEQ_LEN = _env_int("SEQ_LEN", 4)
PERSIST = _env_int("PERSIST", 3)
CALIBRATION_WINDOWS = _env_int("CALIBRATION_WINDOWS", 144)  # ~1 day of 10-min windows
CTX_MIN_CALIBRATION = _env_int("CTX_MIN_CALIBRATION", 50)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "src" / "models" / "lstm_autoencoder.pt")))
SCALER_PATH = Path(os.getenv("SCALER_PATH", str(BASE_DIR / "src" / "models" / "scaler.pkl")))
DATA_PATH = Path(os.getenv("DATA_PATH", str(BASE_DIR / "data" / "historical" / "train.csv")))

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("abnormal_main")

# ---------------- LOAD MODEL & SCALER ----------------
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Data not found: {DATA_PATH}")

model = LSTMAutoencoder(8)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

loader = SmartMeterDataLoader(DATA_PATH)
engineer = FeatureEngineer()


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


seq_buf = deque(maxlen=SEQ_LEN)
calibration_errors = []
calibration_errors_by_ctx = {}
score_buf_by_ctx = {}
thresholds_by_ctx = {}

threshold = None

# ---------------- REAL-TIME LOOP ----------------
for buf in loader.generate_10min_buffers():
    ts = buf[-1]["timestamp"]
    feat = engineer.extract(buf)
    feat_scaled = scaler.transform([feat])[0]

    seq_buf.append(feat_scaled)
    if len(seq_buf) < SEQ_LEN:
        continue

    x = torch.tensor([seq_buf], dtype=torch.float32)

    with torch.no_grad():
        recon = model(x)
        err = torch.mean((x - recon) ** 2).item()

    # -------- Threshold calibration --------
    if threshold is None:
        calibration_errors.append(err)
        if len(calibration_errors) >= CALIBRATION_WINDOWS:
            mu = np.mean(calibration_errors)
            sigma = np.std(calibration_errors)
            threshold = mu + 3 * sigma
            logger.info("Threshold calibrated: %.4f", threshold)
        continue

    ctx = (get_season(ts.month), get_day_part(ts.hour))
    score_buf = score_buf_by_ctx.setdefault(ctx, deque(maxlen=PERSIST))
    score_buf.append(err)
    ctx_threshold = thresholds_by_ctx.get(ctx, threshold)

    if len(score_buf) == PERSIST and all(s > ctx_threshold for s in score_buf):
        logger.info("ABNORMAL | score=%.4f | ctx=%s", err, ctx)
    else:
        logger.info("NORMAL   | score=%.4f | ctx=%s", err, ctx)

    if ctx not in thresholds_by_ctx:
        ctx_errors = calibration_errors_by_ctx.setdefault(ctx, [])
        ctx_errors.append(err)
        if len(ctx_errors) >= CTX_MIN_CALIBRATION:
            mu = np.mean(ctx_errors)
            sigma = np.std(ctx_errors)
            thresholds_by_ctx[ctx] = mu + 3 * sigma