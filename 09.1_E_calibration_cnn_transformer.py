import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import brier_score_loss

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

OUT_METRICS = os.path.join(RESULTS_DIR, "calibration_metrics_cnn_transformer.csv")
OUT_BINS    = os.path.join(RESULTS_DIR, "calibration_bins_cnn_transformer.csv")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]

BATCH = 64
CLIP_X_ABS = 1e3

# calibration bins
N_BINS = 10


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
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.Y_last[i])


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
            norm_first=True,  # must match training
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
# Calibration helpers
# ----------------------------
def reliability_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """
    Returns per-bin stats using fixed-width bins [0,1].
    """
    eps = 1e-12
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
            rows.append({
                "bin": b,
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": 0,
                "mean_pred": None,
                "frac_pos": None,
                "abs_gap": None,
            })
            continue

        mp = float(y_prob[mask].mean())
        fp = float(y_true[mask].mean())
        gap = abs(fp - mp)

        rows.append({
            "bin": b,
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "count": n,
            "mean_pred": mp,
            "frac_pos": fp,
            "abs_gap": gap,
        })

    # ECE: sum over bins of (bin_count/N) * |acc - conf|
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
            line = []
            for c in cols:
                v = r.get(c, "")
                if v is None:
                    line.append("")
                else:
                    line.append(str(v))
            f.write(",".join(line) + "\n")


# ----------------------------
# Main: load data + split
# ----------------------------
print("Loading X/Y...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
X = np.clip(X, -CLIP_X_ABS, CLIP_X_ABS)

with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)
test_idx = np.array(split["indices"]["test"], dtype=np.int64)

print("Test samples:", len(test_idx))

test_ds = TestSeqDataset(X, Y, test_idx)
test_dl = DataLoader(
    test_ds,
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)

y_true_all = Y[test_idx, TARGET_T, :].astype(np.float32)

# ----------------------------
# Load model
# ----------------------------
print("Loading model checkpoint...")
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

# ----------------------------
# Batched inference
# ----------------------------
print("Running inference (batched)...")
use_amp = (DEVICE == "cuda")
all_probs = []

with torch.no_grad():
    for xb, _ in test_dl:
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(xb)
            probs = torch.sigmoid(logits)
        all_probs.append(probs.float().cpu().numpy())

probs_all = np.concatenate(all_probs, axis=0)  # (N_test,4)

# ----------------------------
# Calibration metrics + bins per horizon
# ----------------------------
metrics_rows = []
bins_rows = []

for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i].astype(int)
    yp = probs_all[:, i].astype(float)

    prev = float(yt.mean())
    brier = float(brier_score_loss(yt, yp))

    bin_rows, ece = reliability_bins(yt, yp, n_bins=N_BINS)

    metrics_rows.append({
        "model": "cnn_transformer",
        "horizon": hz,
        "test_prevalence": prev,
        "brier": brier,
        "ece": ece,
        "n_bins": N_BINS,
        "n_test": int(len(yt)),
    })

    for r in bin_rows:
        r_out = dict(r)
        r_out["model"] = "cnn_transformer"
        r_out["horizon"] = hz
        bins_rows.append(r_out)

print("\nCalibration (test):")
for r in metrics_rows:
    print(f"{r['horizon']:>4} | prev {r['test_prevalence']:.4f} | Brier {r['brier']:.5f} | ECE {r['ece']:.5f}")

# ----------------------------
# Save outputs
# ----------------------------
write_csv(
    OUT_METRICS,
    ["model", "horizon", "test_prevalence", "brier", "ece", "n_bins", "n_test"],
    metrics_rows
)

write_csv(
    OUT_BINS,
    ["model", "horizon", "bin", "bin_lo", "bin_hi", "count", "mean_pred", "frac_pos", "abs_gap"],
    bins_rows
)

print("\n✅ Saved:", OUT_METRICS)
print("✅ Saved:", OUT_BINS)
print("Done.")