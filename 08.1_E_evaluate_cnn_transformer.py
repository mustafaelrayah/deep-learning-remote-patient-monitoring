import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

# ----------------------------
# Paths / Config
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_norm_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

MODEL_DIR = os.path.join(BASE_DIR, "models", "cnn_transformer")
MODEL_PATH = os.path.join(MODEL_DIR, "cnn_transformer_best.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]
BATCH = 64
CLIP_X_ABS = 1e3


# ----------------------------
# Dataset
# ----------------------------
class TestSeqDataset(Dataset):
    def __init__(self, X, Y, idx):
        self.X = X[idx]
        self.Y_last = Y[idx, TARGET_T, :].astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])      # (288,105)
        y = torch.from_numpy(self.Y_last[i]) # (4,)
        return x, y


# ----------------------------
# Model (MUST match training)
# ----------------------------
class CNNTransformer(nn.Module):
    def __init__(self, d_in, d_model=64, nhead=4, layers=2, dropout=0.1, n_out=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(d_in, d_model, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,   # must match training
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_out),
        )

    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B,T,d_model)
        z = self.enc(z)                                   # (B,T,d_model)
        h = z[:, -1, :]                                   # last timestep
        return self.head(h)                               # (B,4)


# ----------------------------
# Load split
# ----------------------------
with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)
test_idx = np.array(split["indices"]["test"], dtype=np.int64)

# ----------------------------
# Load + sanitize data
# ----------------------------
print("Loading X/Y...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
X = np.clip(X, -CLIP_X_ABS, CLIP_X_ABS)

assert np.isfinite(X).all(), "X still has NaN/Inf!"
assert np.isfinite(Y).all(), "Y still has NaN/Inf!"

print("Test samples:", len(test_idx))

# ----------------------------
# DataLoader
# ----------------------------
test_ds = TestSeqDataset(X, Y, test_idx)
test_dl = DataLoader(
    test_ds,
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)

# ----------------------------
# Load model
# ----------------------------
print("Loading model checkpoint...")
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)

ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

print("Running inference (batched)...")

all_probs = []
all_true = []

use_amp = (DEVICE == "cuda")

with torch.no_grad():
    for xb, yb in test_dl:
        xb = xb.to(DEVICE, non_blocking=True)

        # AMP is optional; helps speed on RTX
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(xb)
            probs = torch.sigmoid(logits)

        all_probs.append(probs.float().cpu().numpy())
        all_true.append(yb.numpy())

probs = np.concatenate(all_probs, axis=0)   # (N_test,4)
y_true = np.concatenate(all_true, axis=0)   # (N_test,4)

print("\nResults:\n")
for i, hz in enumerate(HORIZONS):
    yt = y_true[:, i]
    yp = probs[:, i]

    if yt.max() == yt.min():
        print(f"{hz:>4} | AUROC: N/A (single class) | AUPRC: N/A (single class)")
        continue

    auroc = roc_auc_score(yt, yp)
    auprc = average_precision_score(yt, yp)
    print(f"{hz:>4} | AUROC: {auroc:.4f} | AUPRC: {auprc:.4f}")

print("\nDone.")