import os
import pickle
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from data_loader import SmartMeterDataLoader
from feature_engineering import FeatureEngineer
from lstm_model import LSTMAutoencoder

torch.backends.cudnn.benchmark = True

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = PROJECT_ROOT / "data" / "historical" / "train.csv"
MODEL_PATH = BASE_DIR / "models" / "lstm_autoencoder.pt"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

SEQ_LEN = 4
BATCH_SIZE = 512
EPOCHS = 8
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Device:", device)

# ---------------- LOAD DATA ----------------
loader = SmartMeterDataLoader(DATA_PATH)
engineer = FeatureEngineer()

features = []
for buf in loader.generate_10min_buffers():
    features.append(engineer.extract(buf))

features = np.array(features, dtype=np.float32)
print("10-min windows:", len(features))

# ---------------- SCALE FEATURES ----------------
scaler = StandardScaler()
features = scaler.fit_transform(features)

os.makedirs(MODEL_PATH.parent, exist_ok=True)
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)
print("💾 Scaler saved")

# ---------------- BUILD SEQUENCES ----------------
def build_sequences(data, seq_len):
    return np.array([data[i:i+seq_len] for i in range(len(data)-seq_len)])

sequences = build_sequences(features, SEQ_LEN)
print("Sequences:", len(sequences))

dataset = TensorDataset(torch.tensor(sequences))
loader_dl = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

# ---------------- MODEL ----------------
model = LSTMAutoencoder(n_features=8).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = torch.nn.MSELoss()

best_loss = float("inf")
patience, wait = 2, 0

# ---------------- TRAIN ----------------
for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []

    for (batch,) in loader_dl:
        batch = batch.to(device)

        recon = model(batch)
        loss = loss_fn(recon, batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    avg = float(np.mean(losses))
    print(f"Epoch {epoch}/{EPOCHS} | Loss {avg:.6f}")

    if avg < best_loss:
        best_loss = avg
        wait = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print("💾 Model saved")
    else:
        wait += 1
        if wait >= patience:
            print("⏹ Early stopping")
            break

print("✅ Training completed")
