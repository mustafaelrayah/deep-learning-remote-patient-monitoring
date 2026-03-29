import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

# ============================================================
# 12_decision_curve_analysis.py
# Decision Curve Analysis (DCA) for CNN+Transformer (test set)
#
# DCA computes "Net Benefit" across threshold probabilities pt:
#   NB = TP/N - FP/N * (pt/(1-pt))
#
# Baselines:
#   - Treat None: NB = 0
#   - Treat All:  NB_all = prevalence - (1-prevalence) * (pt/(1-pt))
#
# Output:
#   figures/decision_curve_cnn_transformer.png
#   data/processed/results/decision_curve_cnn_transformer.csv
# ============================================================

# ----------------------------
# Paths / Config
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
RESULTS_DIR = os.path.join(PROCESSED, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_norm_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_transformer", "cnn_transformer_best.pt")
TEMP_PARAMS = os.path.join(RESULTS_DIR, "temperature_scaling_params.json")

OUT_CSV = os.path.join(RESULTS_DIR, "decision_curve_cnn_transformer.csv")
OUT_PNG = os.path.join(FIG_DIR, "decision_curve_cnn_transformer.png")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]

BATCH = 64
CLIP_X_ABS = 1e3

# DCA threshold grid (avoid 0 and 1 to prevent infinite odds)
PT_GRID = np.linspace(0.01, 0.50, 50)  # typical clinical range for low-prevalence outcomes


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
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        z = self.enc(z)
        h = z[:, -1, :]
        return self.head(h)  # logits


# ----------------------------
# Helpers
# ----------------------------
def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_temps():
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
        print("⚠️ temperature_scaling_params.json not found. Using T=1.0")
    return temps


def batched_logits(model, dl):
    model.eval()
    all_logits, all_true = [], []
    use_amp = (DEVICE == "cuda")

    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)
            all_logits.append(logits.float().cpu().numpy())
            all_true.append(yb.numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_true, axis=0)


def net_benefit(y_true: np.ndarray, y_prob: np.ndarray, pt: float) -> float:
    """
    Net Benefit at threshold probability pt:
      NB = TP/N - FP/N * (pt/(1-pt))
    """
    y_true = y_true.astype(int)
    pred = (y_prob >= pt).astype(int)

    tp = ((pred == 1) & (y_true == 1)).sum()
    fp = ((pred == 1) & (y_true == 0)).sum()
    N = len(y_true)

    w = pt / (1.0 - pt)
    nb = (tp / N) - (fp / N) * w
    return float(nb)


def net_benefit_treat_all(prevalence: float, pt: float) -> float:
    """
    Treat all baseline:
      NB_all = prev - (1-prev) * (pt/(1-pt))
    """
    w = pt / (1.0 - pt)
    return float(prevalence - (1.0 - prevalence) * w)


def write_csv(path, cols, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")


# ----------------------------
# Main
# ----------------------------
print("Loading X/Y + split...")
X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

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

print("Loading model checkpoint...")
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

temps = load_temps()

print("Running inference (batched) to get logits...")
logits_all, y_true_all = batched_logits(model, test_dl)  # (N,4), (N,4)
y_true_all = y_true_all.astype(int)

# Calibrated probabilities per horizon
probs_all = np.zeros_like(logits_all, dtype=np.float64)
for i, hz in enumerate(HORIZONS):
    T = float(temps[hz])
    probs_all[:, i] = sigmoid_np(logits_all[:, i] / T)

# Compute DCA curves + save table rows
print("Computing Decision Curves...")
rows = []

# Prepare plotting
plt.figure()
# Treat-none baseline is always zero:
plt.plot(PT_GRID, np.zeros_like(PT_GRID), linestyle="--", label="Treat none")

for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    yp = probs_all[:, i]
    prev = float(yt.mean())

    nb_model = []
    nb_all = []

    for pt in PT_GRID:
        nbm = net_benefit(yt, yp, float(pt))
        nba = net_benefit_treat_all(prev, float(pt))
        nb_model.append(nbm)
        nb_all.append(nba)

        rows.append({
            "model": "cnn_transformer",
            "horizon": hz,
            "pt": float(pt),
            "prevalence": prev,
            "net_benefit_model": float(nbm),
            "net_benefit_treat_all": float(nba),
            "net_benefit_treat_none": 0.0,
            "T_used": float(temps[hz]),
            "n_test": int(len(yt)),
        })

    nb_model = np.array(nb_model)
    nb_all = np.array(nb_all)

    # Plot model curve
    plt.plot(PT_GRID, nb_model, label=f"{hz} (model)")

    # Plot treat-all baseline for this horizon (thin line, same label group)
    plt.plot(PT_GRID, nb_all, linestyle=":", label=f"{hz} (treat all)")

plt.xlabel("Threshold probability (pt)")
plt.ylabel("Net benefit")
plt.title("Decision Curve Analysis (CNN+Transformer, Temperature-Scaled)")
plt.legend(ncol=2, fontsize=8)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200)
plt.close()

# Save CSV
cols = [
    "model", "horizon", "pt", "prevalence",
    "net_benefit_model", "net_benefit_treat_all", "net_benefit_treat_none",
    "T_used", "n_test"
]
write_csv(OUT_CSV, cols, rows)

print("\n✅ Saved:", OUT_PNG)
print("✅ Saved:", OUT_CSV)
print("Done.")