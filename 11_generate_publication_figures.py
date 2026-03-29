import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

# ============================================================
# 11_generate_publication_figures.py
# Creates:
#   figures/pr_curves_cnn_transformer.png
#   figures/calibration_reliability_cnn_transformer.png
# Optional (if model comparison exists):
#   figures/model_comparison_auroc_auprc.png
# ============================================================

# ----------------------------
# Paths / Config
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(PROCESSED, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_norm_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_transformer", "cnn_transformer_best.pt")
TEMP_PARAMS = os.path.join(RESULTS_DIR, "temperature_scaling_params.json")

# Optional comparison file created by 09_E_model_comparison_table.py
MODEL_COMP_JSON = os.path.join(RESULTS_DIR, "model_comparison.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]

BATCH = 64
CLIP_X_ABS = 1e3

# Calibration plot bins
N_BINS = 10


# ----------------------------
# Dataset
# ----------------------------
class SeqDataset(Dataset):
    def __init__(self, X, Y, idx):
        self.X = X[idx]
        self.Y_last = Y[idx, TARGET_T, :].astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.from_numpy(self.Y_last[i])


# ----------------------------
# Model (must match training)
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
        return self.head(h)                               # logits (B,4)


# ----------------------------
# Helpers
# ----------------------------
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_temps():
    """Load per-horizon temperatures; defaults to 1.0 if file missing."""
    temps = {hz: 1.0 for hz in HORIZONS}
    if os.path.exists(TEMP_PARAMS):
        with open(TEMP_PARAMS, "r", encoding="utf-8") as f:
            d = json.load(f)
        tmap = d.get("temps", {})
        for hz in HORIZONS:
            if hz in tmap:
                temps[hz] = float(tmap[hz])
        print("✅ Using temperature scaling:", temps)
    else:
        print("⚠️ Temperature params not found, using T=1.0")
    return temps


def batched_logits(model, dl):
    """Run model on a dataloader and return logits (N,4) and y_true (N,4)."""
    model.eval()
    all_logits = []
    all_true = []
    use_amp = (DEVICE == "cuda")

    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)
            all_logits.append(logits.float().cpu().numpy())
            all_true.append(yb.numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_true, axis=0)


def reliability_curve(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """
    Returns bin_centers, mean_pred_in_bin, frac_pos_in_bin for non-empty bins.
    """
    y_prob = np.clip(y_prob, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_centers = []
    mean_pred = []
    frac_pos = []

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)

        if mask.sum() == 0:
            continue

        mp = float(y_prob[mask].mean())
        fp = float(y_true[mask].mean())
        bin_centers.append((lo + hi) / 2.0)
        mean_pred.append(mp)
        frac_pos.append(fp)

    return np.array(bin_centers), np.array(mean_pred), np.array(frac_pos)


# ----------------------------
# Main
# ----------------------------
print("Loading X/Y + split...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

# Sanitize for stability/consistency
X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
X = np.clip(X, -CLIP_X_ABS, CLIP_X_ABS)

with open(SPLIT, "r", encoding="utf-8") as f:
    split = json.load(f)
test_idx = np.array(split["indices"]["test"], dtype=np.int64)

print("Test samples:", len(test_idx))

test_dl = DataLoader(
    SeqDataset(X, Y, test_idx),
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)

print("Loading model...")
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

temps = load_temps()

print("Running inference to get logits...")
logits_all, y_true_all = batched_logits(model, test_dl)  # (N,4), (N,4)
y_true_all = y_true_all.astype(int)

# Build calibrated probabilities per horizon
probs_all = np.zeros_like(logits_all, dtype=np.float64)
for i, hz in enumerate(HORIZONS):
    T = float(temps[hz])
    probs_all[:, i] = sigmoid_np(logits_all[:, i] / T)

# ============================================================
# FIGURE 1: Precision–Recall Curves (CNN+Transformer)
# ============================================================
print("Generating PR curve figure...")
plt.figure()
for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    yp = probs_all[:, i]
    ap = average_precision_score(yt, yp)
    prec, rec, _ = precision_recall_curve(yt, yp)
    # Note: sklearn returns recall ascending; plotting is fine either way
    plt.plot(rec, prec, label=f"{hz} (AP={ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curves (CNN+Transformer, Temperature-Scaled)")
plt.legend()
plt.tight_layout()
pr_path = os.path.join(FIG_DIR, "pr_curves_cnn_transformer.png")
plt.savefig(pr_path, dpi=200)
plt.close()

# ============================================================
# FIGURE 2: Calibration Reliability Curves
# ============================================================
print("Generating calibration reliability figure...")
plt.figure()

# Perfect calibration line
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")

for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    yp = probs_all[:, i]
    centers, mean_pred, frac_pos = reliability_curve(yt, yp, n_bins=N_BINS)
    # Plot predicted probability (x) vs observed fraction positive (y)
    plt.plot(mean_pred, frac_pos, marker="o", label=hz)

plt.xlabel("Mean predicted risk (per bin)")
plt.ylabel("Observed event rate (per bin)")
plt.title(f"Reliability Diagram (CNN+Transformer, {N_BINS} bins, Temperature-Scaled)")
plt.legend()
plt.tight_layout()
cal_path = os.path.join(FIG_DIR, "calibration_reliability_cnn_transformer.png")
plt.savefig(cal_path, dpi=200)
plt.close()

# ============================================================
# OPTIONAL FIGURE 3: Model Comparison Bars (from model_comparison.json)
# ============================================================
if os.path.exists(MODEL_COMP_JSON):
    print("Generating model comparison bar figure...")
    with open(MODEL_COMP_JSON, "r", encoding="utf-8") as f:
        rows = json.load(f)

    # Organize: metrics[model][horizon] = {auroc, auprc}
    metrics = {}
    for r in rows:
        m = r["model"]
        hz = r["horizon"]
        metrics.setdefault(m, {})[hz] = r

    # Only plot if both models exist
    if "bilstm" in metrics and "cnn_transformer" in metrics:
        horizons = HORIZONS
        bilstm_auroc = [metrics["bilstm"][hz]["auroc"] for hz in horizons]
        ct_auroc     = [metrics["cnn_transformer"][hz]["auroc"] for hz in horizons]
        bilstm_auprc = [metrics["bilstm"][hz]["auprc"] for hz in horizons]
        ct_auprc     = [metrics["cnn_transformer"][hz]["auprc"] for hz in horizons]

        x = np.arange(len(horizons))
        width = 0.35

        plt.figure(figsize=(10, 4))

        # AUROC subplot-like in same figure using two axes? Keep simple: 2 panels vertically not allowed by your rules.
        # So we do one figure with AUPRC bars only (most important for imbalance),
        # and we write AUROC values into the title text.
        plt.bar(x - width/2, bilstm_auprc, width, label="BiLSTM AUPRC")
        plt.bar(x + width/2, ct_auprc, width, label="CNN+Transformer AUPRC")

        plt.xticks(x, horizons)
        plt.ylabel("AUPRC")
        plt.title("Model Comparison on Test Set (AUPRC)")
        plt.legend()
        plt.tight_layout()
        cmp_path = os.path.join(FIG_DIR, "model_comparison_auprc.png")
        plt.savefig(cmp_path, dpi=200)
        plt.close()
else:
    print("model_comparison.json not found, skipping optional comparison plot.")

print("\n✅ Saved figures to:", FIG_DIR)
print(" -", pr_path)
print(" -", cal_path)
if os.path.exists(os.path.join(FIG_DIR, "model_comparison_auprc.png")):
    print(" -", os.path.join(FIG_DIR, "model_comparison_auprc.png"))
print("Done.")