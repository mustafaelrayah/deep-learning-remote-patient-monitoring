import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ============================================================
# 13_precision_lift_and_score_plots.py
# Generates:
#   - Precision@K curve
#   - Lift curve
#   - Separate score distribution plots per horizon
# ============================================================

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

OUT_PRECISION_K_CSV = os.path.join(RESULTS_DIR, "precision_at_k_cnn_transformer.csv")
OUT_LIFT_CSV = os.path.join(RESULTS_DIR, "lift_curve_cnn_transformer.csv")
OUT_SCORE_SUMMARY_CSV = os.path.join(RESULTS_DIR, "score_distribution_summary_cnn_transformer.csv")

OUT_PRECISION_K_PNG = os.path.join(FIG_DIR, "precision_at_k_cnn_transformer.png")
OUT_LIFT_PNG = os.path.join(FIG_DIR, "lift_curve_cnn_transformer.png")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]

BATCH = 64
CLIP_X_ABS = 1e3

# K as top % of patients flagged
TOP_PCTS = [0.1, 0.5, 1, 2, 5, 10, 20, 30, 40, 50]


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
# Model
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
        return self.head(h)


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
        print("⚠️ No temperature scaling file found. Using T=1.0")
    return temps


def batched_logits(model, dl):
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


def precision_at_top_pct(y_true: np.ndarray, y_score: np.ndarray, pct: float):
    n = len(y_true)
    k = max(1, int(np.ceil(n * pct / 100.0)))

    order = np.argsort(-y_score)  # descending
    top_idx = order[:k]

    y_top = y_true[top_idx]
    precision = float(y_top.mean())
    prevalence = float(y_true.mean())
    lift = precision / (prevalence + 1e-12)

    return {
        "top_pct": float(pct),
        "k": int(k),
        "precision_at_k": precision,
        "prevalence": prevalence,
        "lift": float(lift),
        "n_positives_in_top_k": int(y_top.sum()),
    }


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

print("Running inference...")
logits_all, y_true_all = batched_logits(model, test_dl)
y_true_all = y_true_all.astype(int)

# calibrated probabilities
probs_all = np.zeros_like(logits_all, dtype=np.float64)
for i, hz in enumerate(HORIZONS):
    probs_all[:, i] = sigmoid_np(logits_all[:, i] / float(temps[hz]))

# ---------------------------------------------------------
# 1) Precision@K + Lift table
# ---------------------------------------------------------
precision_rows = []
lift_rows = []

for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    ys = probs_all[:, i]

    for pct in TOP_PCTS:
        r = precision_at_top_pct(yt, ys, pct)
        row = {
            "model": "cnn_transformer",
            "horizon": hz,
            **r
        }
        precision_rows.append(row)
        lift_rows.append(row.copy())

write_csv(
    OUT_PRECISION_K_CSV,
    ["model", "horizon", "top_pct", "k", "precision_at_k", "prevalence", "lift", "n_positives_in_top_k"],
    precision_rows
)

write_csv(
    OUT_LIFT_CSV,
    ["model", "horizon", "top_pct", "k", "precision_at_k", "prevalence", "lift", "n_positives_in_top_k"],
    lift_rows
)

# ---------------------------------------------------------
# 2) Precision@K plot
# ---------------------------------------------------------
plt.figure()
for hz in HORIZONS:
    rows_h = [r for r in precision_rows if r["horizon"] == hz]
    x = [r["top_pct"] for r in rows_h]
    y = [r["precision_at_k"] for r in rows_h]
    plt.plot(x, y, marker="o", label=hz)

plt.xlabel("Top % of patients flagged")
plt.ylabel("Precision@K")
plt.title("Precision at Top-K Alert Rates (CNN+Transformer)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_PRECISION_K_PNG, dpi=200)
plt.close()

# ---------------------------------------------------------
# 3) Lift curve plot
# ---------------------------------------------------------
plt.figure()
for hz in HORIZONS:
    rows_h = [r for r in lift_rows if r["horizon"] == hz]
    x = [r["top_pct"] for r in rows_h]
    y = [r["lift"] for r in rows_h]
    plt.plot(x, y, marker="o", label=hz)

plt.axhline(1.0, linestyle="--", label="Random baseline")
plt.xlabel("Top % of patients flagged")
plt.ylabel("Lift over prevalence")
plt.title("Lift Curve (CNN+Transformer)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_LIFT_PNG, dpi=200)
plt.close()

# ---------------------------------------------------------
# 4) Score distribution summary CSV
# ---------------------------------------------------------
score_rows = []
for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    ys = probs_all[:, i]

    pos_scores = ys[yt == 1]
    neg_scores = ys[yt == 0]

    score_rows.append({
        "model": "cnn_transformer",
        "horizon": hz,
        "n_positive": int((yt == 1).sum()),
        "n_negative": int((yt == 0).sum()),
        "positive_mean_score": float(pos_scores.mean()) if len(pos_scores) else None,
        "negative_mean_score": float(neg_scores.mean()) if len(neg_scores) else None,
        "positive_median_score": float(np.median(pos_scores)) if len(pos_scores) else None,
        "negative_median_score": float(np.median(neg_scores)) if len(neg_scores) else None,
        "positive_p90_score": float(np.quantile(pos_scores, 0.9)) if len(pos_scores) else None,
        "negative_p90_score": float(np.quantile(neg_scores, 0.9)) if len(neg_scores) else None,
    })

write_csv(
    OUT_SCORE_SUMMARY_CSV,
    [
        "model", "horizon", "n_positive", "n_negative",
        "positive_mean_score", "negative_mean_score",
        "positive_median_score", "negative_median_score",
        "positive_p90_score", "negative_p90_score"
    ],
    score_rows
)

# ---------------------------------------------------------
# 5) Score distribution plots (one figure per horizon)
# ---------------------------------------------------------
score_plot_paths = []

for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    ys = probs_all[:, i]

    pos_scores = ys[yt == 1]
    neg_scores = ys[yt == 0]

    plt.figure()

    # Negative (background)
    if len(neg_scores):
        plt.hist(
            neg_scores,
            bins=40,
            density=True,
            alpha=0.4,
            label="Negative",
            histtype="stepfilled"
        )

    # Positive (highlighted)
    if len(pos_scores):
        plt.hist(
            pos_scores,
            bins=40,
            density=True,
            alpha=0.9,
            linewidth=2,
            label="Positive",
            histtype="step"
        )

    # Median markers
    if len(neg_scores):
        plt.axvline(np.median(neg_scores), linestyle="--", linewidth=1)
    if len(pos_scores):
        plt.axvline(np.median(pos_scores), linestyle="-", linewidth=1.5)

    plt.xlabel("Predicted Risk")
    plt.ylabel("Density")
    plt.title(f"Predicted Risk Distribution ({hz} Horizon)")
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, f"score_distribution_{hz}_cnn_transformer.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    score_plot_paths.append(out_path)

print("\n✅ Saved:")
print(" -", OUT_PRECISION_K_PNG)
print(" -", OUT_LIFT_PNG)
for p in score_plot_paths:
    print(" -", p)
print(" -", OUT_PRECISION_K_CSV)
print(" -", OUT_LIFT_CSV)
print(" -", OUT_SCORE_SUMMARY_CSV)
print("Done.")