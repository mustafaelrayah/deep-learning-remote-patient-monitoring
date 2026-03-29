import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

OUT_DIR = os.path.join(BASE_DIR, "models", "bilstm")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH = 64
EPOCHS = 10
LR = 3e-4

# We'll train on a single timestep target: risk at t=288 (end of 24h window)
# using the last timestep labels (t=287). This is simplest for deployment.
# Later we can train full sequence-to-sequence.
TARGET_T = 287

class MimicSeqDataset(Dataset):
    def __init__(self, X, Y, idx):
        self.X = X[idx]
        self.Y = Y[idx]
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):
        x = self.X[i]                 # (288,105)
        y = self.Y[i, TARGET_T, :]    # (4,)
        return torch.from_numpy(x), torch.from_numpy(y)

class BiLSTMHead(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.2, n_heads=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_in, hidden_size=hidden,
            num_layers=layers, dropout=dropout if layers>1 else 0.0,
            bidirectional=True, batch_first=True
        )
        self.fc = nn.Sequential(
            nn.LayerNorm(hidden*2),
            nn.Linear(hidden*2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_heads)
        )
    def forward(self, x):
        out, _ = self.lstm(x)     # (B,288,2H)
        h = out[:, -1, :]         # last timestep summary
        logits = self.fc(h)       # (B,4)
        return logits

def compute_pos_weight(Y_train):
    # Y_train: (N,4) for TARGET_T
    p = Y_train.mean(axis=0) + 1e-8
    w = (1.0 - p) / p
    return torch.tensor(w, dtype=torch.float32)

# Load
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

# Fix NaN / Inf values (critical for training stability)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

# Optional safety clamp (prevents exploding gradients)
X = np.clip(X, -1e6, 1e6)

# Safety check
assert np.isfinite(X).all(), "X still contains NaN/Inf!"
assert np.isfinite(Y).all(), "Y still contains NaN/Inf!"

with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)

train_idx = np.array(split["indices"]["train"], dtype=np.int64)
val_idx   = np.array(split["indices"]["val"], dtype=np.int64)
test_idx  = np.array(split["indices"]["test"], dtype=np.int64)

Y_train_last = Y[train_idx, TARGET_T, :]
pos_weight = compute_pos_weight(Y_train_last).to(DEVICE)
print("pos_weight:", pos_weight.detach().cpu().numpy().tolist())

train_ds = MimicSeqDataset(X, Y, train_idx)
val_ds   = MimicSeqDataset(X, Y, val_idx)

train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
val_dl   = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

model = BiLSTMHead(d_in=X.shape[2]).to(DEVICE)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.AdamW(model.parameters(), lr=LR)

best_val = 1e9
best_path = os.path.join(OUT_DIR, "bilstm_best.pt")

for epoch in range(1, EPOCHS+1):
    model.train()
    tr_loss = 0.0
    for xb, yb in train_dl:
        xb = xb.to(DEVICE)
        yb = yb.to(DEVICE)
        opt.zero_grad()
        logits = model(xb)
        loss = crit(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tr_loss += loss.item() * xb.size(0)
    tr_loss /= len(train_ds)

    model.eval()
    va_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            logits = model(xb)
            loss = crit(logits, yb)
            va_loss += loss.item() * xb.size(0)
    va_loss /= len(val_ds)

    print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f}")

    if va_loss < best_val:
        best_val = va_loss
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_loss": best_val}, best_path)
        print("✅ saved best:", best_path)

print("Done. Best val loss:", best_val)