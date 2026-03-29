import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Paths / Config
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_norm_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

OUT_DIR = os.path.join(BASE_DIR, "models", "cnn_transformer")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH = 64
EPOCHS = 25

# Transformers are more sensitive than LSTMs: use a lower LR by default
LR = 1e-4

TARGET_T = 287

# Stronger clipping to avoid attention softmax / activation blow-ups
CLIP_X_ABS = 1e3


# ----------------------------
# Dataset
# ----------------------------
class DS(Dataset):
    def __init__(self, X, Y, idx):
        self.X = X[idx]
        self.Y_last = Y[idx, TARGET_T, :]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])      # (288,105)
        y = torch.from_numpy(self.Y_last[i]) # (4,)
        return x, y


# ----------------------------
# Model
# ----------------------------
class CNNTransformer(nn.Module):
    def __init__(self, d_in, d_model=64, nhead=4, layers=2, dropout=0.1, n_out=4):
        super().__init__()

        # Local temporal patterns (conv over time)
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
            norm_first=True,   # helps stability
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
        # x: (B, T, F) -> conv expects (B, F, T)
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)  # (B,T,d_model)
        z = self.enc(z)                                   # (B,T,d_model)
        h = z[:, -1, :]                                   # last timestep
        return self.head(h)                               # (B,4)


def compute_pos_weight(Y_train_last):
    # Y_train_last: (N,4)
    p = Y_train_last.mean(axis=0) + 1e-8
    w = (1.0 - p) / p
    return torch.tensor(w, dtype=torch.float32)


# ----------------------------
# Load split first (so we can print useful stats)
# ----------------------------
with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)
train_idx = np.array(split["indices"]["train"], dtype=np.int64)
val_idx   = np.array(split["indices"]["val"], dtype=np.int64)
test_idx  = np.array(split["indices"]["test"], dtype=np.int64)

# ----------------------------
# Load + sanitize data (CRITICAL)
# ----------------------------
print("Loading X/Y...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

# Replace NaN/Inf with 0
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

# Clamp to avoid transformer numeric instability
X = np.clip(X, -CLIP_X_ABS, CLIP_X_ABS)

# Safety assertions (fail fast)
assert np.isfinite(X).all(), "X still has NaN/Inf after cleaning!"
assert np.isfinite(Y).all(), "Y still has NaN/Inf after cleaning!"

print("X shape:", X.shape, "Y shape:", Y.shape)
print("X max abs:", float(np.max(np.abs(X))))
print("Train/Val/Test stays:", len(train_idx), len(val_idx), len(test_idx))

# ----------------------------
# Compute pos_weight on training labels only
# ----------------------------
Y_train_last = Y[train_idx, TARGET_T, :]
pos_w = compute_pos_weight(Y_train_last).to(DEVICE)
print("pos_weight:", pos_w.detach().cpu().numpy().tolist())

# ----------------------------
# DataLoaders
# ----------------------------
train_ds = DS(X, Y, train_idx)
val_ds   = DS(X, Y, val_idx)

train_dl = DataLoader(
    train_ds,
    batch_size=BATCH,
    shuffle=True,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)
val_dl = DataLoader(
    val_ds,
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)

# Quick batch sanity check (detects ordering/cleaning mistakes)
xb0, yb0 = next(iter(train_dl))
print("First batch finite? X:", torch.isfinite(xb0).all().item(), "Y:", torch.isfinite(yb0).all().item())
print("First batch X max abs:", float(xb0.abs().max()))

# ----------------------------
# Model / Loss / Optimizer
# ----------------------------
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
opt = torch.optim.AdamW(model.parameters(), lr=LR)

best_val = 1e9
best_path = os.path.join(OUT_DIR, "cnn_transformer_best.pt")

# Optional: mixed precision for speed + stability on RTX GPUs
use_amp = (DEVICE == "cuda")
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

print("Using device:", DEVICE, "| AMP:", use_amp)
print("Training...")

for epoch in range(1, EPOCHS + 1):
    # ---- Train ----
    model.train()
    tr_sum = 0.0

    for xb, yb in train_dl:
        xb = xb.to(DEVICE, non_blocking=True)
        yb = yb.to(DEVICE, non_blocking=True)

        opt.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(xb)

            # Tripwire: catch NaNs early
            if not torch.isfinite(logits).all():
                print("❌ Non-finite logits detected. xb max abs:", float(xb.abs().max()))
                raise SystemExit(1)

            loss = crit(logits, yb)

            if not torch.isfinite(loss):
                print("❌ Non-finite loss detected. logits max abs:", float(logits.abs().max()))
                raise SystemExit(1)

        scaler.scale(loss).backward()

        # Clip gradients (helps stability)
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        scaler.step(opt)
        scaler.update()

        tr_sum += loss.item() * xb.size(0)

    tr_loss = tr_sum / len(train_ds)

    # ---- Val ----
    model.eval()
    va_sum = 0.0
    with torch.no_grad():
        for xb, yb in val_dl:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)
                loss = crit(logits, yb)

            va_sum += loss.item() * xb.size(0)

    va_loss = va_sum / len(val_ds)

    print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} | val loss {va_loss:.4f}")

    if va_loss < best_val:
        best_val = va_loss
        torch.save(
            {"model": model.state_dict(), "epoch": epoch, "val_loss": best_val},
            best_path
        )
        print("✅ saved best:", best_path)

print("Done. Best val loss:", best_val)