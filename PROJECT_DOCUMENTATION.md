# Energy Abnormal Detection (Prod)

This project detects abnormal behavior in smart-meter time series using an LSTM autoencoder. It is designed for **anomaly detection** (not theft classification).

**Scope**
- Detect unusual consumption behavior from 5-second meter telemetry.
- Provide interpretable anomaly flags for operational review.

---

## Overview
The system converts raw meter readings into 10-minute windows, extracts statistical features, and feeds sequences into an LSTM autoencoder. The model learns “normal” patterns and assigns a reconstruction error score to each window. Abnormal windows are flagged when scores exceed a calibrated threshold for **three consecutive windows**.

---

## Technique (Why This Works)
**LSTM Autoencoder** is an unsupervised method. It is trained only on normal-like data to reconstruct typical patterns. When a new pattern is unusual, the reconstruction error increases. This makes it well-suited for **abnormal behavior detection** when labels are limited or unavailable.

---

## End-to-End Workflow (Process)
### 1) Data Ingestion
- Read CSV input containing 5-second smart-meter samples.
- Identify timestamp column (`timestamp`, `timeStamp`, `time`, `datetime`, `DateTime`).
- Ensure required columns exist: `Power`, `Voltage`, `Current`, `PF`.
- Filter invalid values (Voltage not in 100–300, PF not in 0–1).

### 2) Windowing (10-minute buffers)
- Consecutive 5-second rows are grouped into 10-minute windows.
- Each window becomes one inference unit.

### 3) Feature Engineering
For each 10-minute window, compute 8 features:
- `power_mean`, `power_std`, `power_max`
- `voltage_mean`, `voltage_std`
- `current_mean`
- `pf_mean`, `pf_std`

### 4) Scaling
- Apply `StandardScaler` to features so the model sees normalized input.

### 5) Sequence Building
- Combine **4 consecutive windows** (`SEQ_LEN = 4`) into one sequence.
- This captures short-term temporal behavior.

### 6) Model Inference (Reconstruction)
- Feed the sequence into the LSTM autoencoder.
- Model outputs a reconstructed sequence.

### 7) Reconstruction Error
- Compute error using Mean Squared Error (MSE):
```
error = mean((input - reconstruction)^2)
```
- Low error = normal; high error = abnormal.

### 8) Thresholding + Persistence
- Compare each error to `threshold_used`.
- Mark **ABNORMAL** only if **3 consecutive** errors exceed threshold.

---

## Training Workflow (Detailed)
1. Load and clean training CSV.
2. Generate 10-minute windows.
3. Extract 8 features per window.
4. Fit `StandardScaler` and transform features.
5. Build sequences of length 4.
6. Train LSTM autoencoder to minimize reconstruction error.
7. Save:
   - `src/models/lstm_autoencoder.pt`
   - `src/models/scaler.pkl`

---

## Prediction Workflow (Detailed)
1. Load model and scaler.
2. Read new CSV and create 10-minute windows.
3. Extract + scale features.
4. Form sequences and predict reconstructions.
5. Compute reconstruction error for each window.
6. Apply thresholds and persistence rule.

---

## Threshold Calculation (Explained)
### 1) Global Calibration
- Collect errors from the first `CALIBRATION_WINDOWS` (default 144).
- Compute:
```
threshold = mean(errors) + 3 * std(errors)
```
- This is the **initial baseline**.

### 2) Context Thresholds
- Define context as `(Season, DayPart)`.
- After `CTX_MIN_CALIBRATION` (default 50) errors per context:
```
context_threshold = mean(ctx_errors) + 3 * std(ctx_errors)
```

### 3) Which Threshold Is Used
```
if context_threshold exists:
    threshold_used = context_threshold
else:
    threshold_used = global threshold
```

---

## Abnormal Decision Rule (Persistence)
A window is labeled **ABNORMAL** only when:
- **3 consecutive** windows exceed `threshold_used`.

This reduces false positives from short spikes.

---

## Explainability (Top Feature)
For each window, the system computes which feature deviates most from its running mean:
- `top_feature`: feature with highest z-score
- `top_feature_z`: its deviation magnitude

This provides a quick, human-readable hint about *why* a window was flagged.

---

## Project Structure
- `app.py` — Streamlit UI for interactive analysis and visualization.
- `main.py` — CLI/batch runner (same logic without UI).
- `data/historical/train.csv` — Training data used for the model.
- `src/data_loader.py` — CSV ingestion, timestamp parsing, sanity filtering, 10-minute buffers.
- `src/feature_engineering.py` — 8-feature extraction.
- `src/lstm_model.py` — LSTM autoencoder definition.
- `src/train_lstm.py` — Model training pipeline.
- `src/models/lstm_autoencoder.pt` — Trained model weights.
- `src/models/scaler.pkl` — StandardScaler for features.

---

## Input CSV Requirements
CSV must include:
- Timestamp column named one of: `timestamp`, `timeStamp`, `time`, `datetime`, `DateTime`
- Columns: `Power`, `Voltage`, `Current`, `PF`

Filtering rules:
- `Voltage` between 100 and 300
- `PF` between 0 and 1
- Rows outside these ranges are dropped.

---

## Outputs
The app returns a table with:
- `score` (reconstruction error)
- `threshold` and `threshold_used`
- `status` (NORMAL/ABNORMAL/CALIBRATING)
- `top_feature` + `top_feature_z`

---

## Configuration (Environment Variables)
You can override defaults by setting:
- `MODEL_PATH` — path to `lstm_autoencoder.pt`
- `SCALER_PATH` — path to `scaler.pkl`
- `DATA_PATH` — CSV path for `main.py`
- `SEQ_LEN` — sequence length (default `4`)
- `PERSIST` — consecutive windows required (default `3`)
- `CALIBRATION_WINDOWS` — global calibration windows (default `144`)
- `CTX_MIN_CALIBRATION` — context calibration windows (default `50`)
- `LOG_LEVEL` — logging level (`INFO`, `DEBUG`, ...)

---

## Run the App (UI)
```powershell
cd C:\theft_detection\energy_abnormal_detection_prod
streamlit run app.py
```

## Run the Batch Script
```powershell
cd C:\theft_detection\energy_abnormal_detection_prod
python main.py
```

---

## Notes
- This system is for **abnormal behavior detection**, not theft classification.
- For production, add monitoring, alerting, and automated retraining.