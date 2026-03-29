import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models", "bilstm")

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")
MODEL_PATH = os.path.join(MODEL_DIR, "bilstm_best.pt")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]
BATCH = 64  # safe for your GPU; if still tight use 32


class BiLSTMHead(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.2, n_heads=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_in,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_heads),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        h = out[:, -1, :]
        return self.fc(h)


class TestSeqDataset(Dataset):
    def __init__(self, X, Y, idx):
        self.X = X[idx]
        self.Y_last = Y[idx, TARGET_T, :]  # (N,4)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])          # (288,105)
        y = torch.from_numpy(self.Y_last[i])     # (4,)
        return x, y


print("Loading data...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

# Clean NaN/Inf (same as training)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)

test_idx = np.array(split["indices"]["test"], dtype=np.int64)
print("Test samples:", len(test_idx))

test_ds = TestSeqDataset(X, Y, test_idx)
test_dl = DataLoader(test_ds, batch_size=BATCH, shuffle=False, num_workers=0, pin_memory=(DEVICE == "cuda"))

print("Loading model...")
model = BiLSTMHead(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

print("Running inference (batched)...")
all_probs = []
all_true = []

with torch.no_grad():
    for xb, yb in test_dl:
        xb = xb.to(DEVICE, non_blocking=True)
        logits = model(xb)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_true.append(yb.numpy())

probs = np.concatenate(all_probs, axis=0)   # (N_test, 4)
y_true = np.concatenate(all_true, axis=0)   # (N_test, 4)

print("\nResults:\n")
for i, horizon in enumerate(HORIZONS):
    yt = y_true[:, i]
    yp = probs[:, i]

    # Edge-case safety: if a horizon has no positives in test, metrics fail
    if yt.max() == yt.min():
        print(f"{horizon:>4} | AUROC: N/A (single class) | AUPRC: N/A (single class)")
        continue

    auroc = roc_auc_score(yt, yp)
    auprc = average_precision_score(yt, yp)
    print(f"{horizon:>4} | AUROC: {auroc:.4f} | AUPRC: {auprc:.4f}")