import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import brier_score_loss

# ============================================================
# 09.2 Temperature Scaling Calibration (per-horizon)
# - Fit temperature T on VALIDATION logits (not test)
# - Apply to TEST to improve probability calibration (ECE/Brier)
# - Keeps ranking mostly intact (AUROC/AUPRC ~same)
# ============================================================

# ----------------------------
# Paths / Config
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(PROCESSED, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_norm_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_transformer", "cnn_transformer_best.pt")

OUT_PARAMS = os.path.join(RESULTS_DIR, "temperature_scaling_params.json")
OUT_METRICS = os.path.join(RESULTS_DIR, "calibration_metrics_cnn_transformer_temp_scaled.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]

BATCH = 64
CLIP_X_ABS = 1e3
N_BINS = 10


# ----------------------------
# Dataset
# ----------------------------
class SeqDataset(Dataset):
    """
    Returns (x, y_last) for a given index list.
    x: (288,105)
    y_last: (4,) labels at TARGET_T
    """
    def __init__(self, X, Y, idx):
        self.X = X[idx]
        self.Y_last = Y[idx, TARGET_T, :].astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.Y_last[i])


# ----------------------------
# Model (MUST match training)
# ----------------------------
class CNNTransformer(nn.Module):
    """
    Same architecture used in 08_train_cnn_transformer_multihorizon.py
    IMPORTANT: d_model=64, layers=2, norm_first=True must match.
    """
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
            norm_first=True,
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
        return self.head(h)                               # (B,4) logits


# ----------------------------
# Calibration helpers
# ----------------------------
def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """
    Fixed-width bins in [0,1], returns:
    - list of bin rows
    - ECE (Expected Calibration Error)
    """
    y_prob = np.clip(y_prob, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)

        n = int(mask.sum())
        if n == 0:
            rows.append({"bin": b, "count": 0, "mean_pred": None, "frac_pos": None, "abs_gap": None})
            continue

        mp = float(y_prob[mask].mean())
        fp = float(y_true[mask].mean())
        gap = abs(fp - mp)
        rows.append({"bin": b, "count": n, "mean_pred": mp, "frac_pos": fp, "abs_gap": gap})

    N = max(int(len(y_true)), 1)
    ece = 0.0
    for r in rows:
        if r["count"] > 0:
            ece += (r["count"] / N) * float(r["abs_gap"])
    return rows, float(ece)


def write_csv(path, cols, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")


# ----------------------------
# Collect logits + labels (batched)
# ----------------------------
def collect_logits_and_labels(model, dl):
    """
    Runs the model over a dataloader and returns:
    - logits: (N,4) float32 (on CPU)
    - y_true: (N,4) float32 (on CPU)
    """
    model.eval()
    all_logits = []
    all_true = []

    use_amp = (DEVICE == "cuda")
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)  # (B,4)
            all_logits.append(logits.float().cpu().numpy())
            all_true.append(yb.numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_true, axis=0)


# ----------------------------
# Temperature fitting (per horizon)
# ----------------------------
def fit_temperature_binary(logits_np, y_np, max_iter=200, lr=0.05):
    """
    Fit a single temperature T > 0 by minimizing NLL on validation.
    For numerical stability, we optimize log_T, then T = exp(log_T).
    """
    logits = torch.tensor(logits_np, dtype=torch.float32, device=DEVICE)
    y = torch.tensor(y_np, dtype=torch.float32, device=DEVICE)

    # Start at T=1.0 -> log_T=0
    log_T = torch.zeros((), dtype=torch.float32, device=DEVICE, requires_grad=True)

    opt = torch.optim.LBFGS([log_T], lr=lr, max_iter=max_iter)

    bce = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad(set_to_none=True)
        T = torch.exp(log_T) + 1e-8
        loss = bce(logits / T, y)
        loss.backward()
        return loss

    opt.step(closure)
    T_final = float(torch.exp(log_T).detach().cpu().item())
    return max(T_final, 1e-6)


def apply_temperature(logits_np, T):
    """
    Convert logits -> calibrated probabilities using sigmoid(logits / T)
    """
    z = logits_np / float(T)
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------
# Main
# ----------------------------
print("Loading X/Y...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

# Clean NaN/Inf and clamp (same as training/eval)
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
X = np.clip(X, -CLIP_X_ABS, CLIP_X_ABS)

with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)

val_idx  = np.array(split["indices"]["val"], dtype=np.int64)
test_idx = np.array(split["indices"]["test"], dtype=np.int64)

print("Val samples:", len(val_idx), "| Test samples:", len(test_idx))

val_dl = DataLoader(
    SeqDataset(X, Y, val_idx),
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)
test_dl = DataLoader(
    SeqDataset(X, Y, test_idx),
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)

print("Loading model checkpoint...")
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

# Collect logits + labels
print("Collecting VALIDATION logits...")
val_logits, val_true = collect_logits_and_labels(model, val_dl)

print("Collecting TEST logits...")
test_logits, test_true = collect_logits_and_labels(model, test_dl)

# Fit temperature per horizon on validation
temps = {}
for i, hz in enumerate(HORIZONS):
    print(f"Fitting temperature for {hz}...")
    T = fit_temperature_binary(val_logits[:, i], val_true[:, i])
    temps[hz] = T
    print(f"  T({hz}) = {T:.4f}")

# Evaluate calibration before/after on test
rows = []
print("\nCalibration on TEST (before vs after temp scaling):")
for i, hz in enumerate(HORIZONS):
    yt = test_true[:, i].astype(int)

    # BEFORE: raw sigmoid(logits)
    p_raw = apply_temperature(test_logits[:, i], T=1.0)
    prev = float(yt.mean())
    brier_raw = float(brier_score_loss(yt, p_raw))
    _, ece_raw = reliability_bins(yt, p_raw, n_bins=N_BINS)

    # AFTER: sigmoid(logits / T)
    T = temps[hz]
    p_cal = apply_temperature(test_logits[:, i], T=T)
    brier_cal = float(brier_score_loss(yt, p_cal))
    _, ece_cal = reliability_bins(yt, p_cal, n_bins=N_BINS)

    rows.append({
        "model": "cnn_transformer",
        "horizon": hz,
        "test_prevalence": prev,
        "T": float(T),
        "brier_raw": brier_raw,
        "ece_raw": ece_raw,
        "brier_cal": brier_cal,
        "ece_cal": ece_cal,
        "n_test": int(len(yt)),
        "n_bins": int(N_BINS),
    })

    print(f"{hz:>4} | prev {prev:.4f} | "
          f"Brier raw {brier_raw:.5f} -> cal {brier_cal:.5f} | "
          f"ECE raw {ece_raw:.5f} -> cal {ece_cal:.5f}")

# Save temperature params
with open(OUT_PARAMS, "w", encoding="utf-8") as f:
    json.dump({"target_t": TARGET_T, "temps": temps}, f, indent=2)

# Save metrics CSV
write_csv(
    OUT_METRICS,
    ["model", "horizon", "test_prevalence", "T", "brier_raw", "ece_raw", "brier_cal", "ece_cal", "n_test", "n_bins"],
    rows
)

print("\n✅ Saved:", OUT_PARAMS)
print("✅ Saved:", OUT_METRICS)
print("Done.")