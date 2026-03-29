import os, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 10_E_threshold_analysis.py
# - Uses CNN+Transformer best checkpoint
# - (Optional) applies Temperature Scaling if params file exists
# - Computes practical operating points for RPM escalation:
#     * thresholds for top X% alert rates
#     * thresholds for fixed alerts per 100 patients
#     * precision / recall / F1 at those thresholds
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

# If you ran 09.2, this file will exist. If not, script still works with T=1.0
TEMP_PARAMS = os.path.join(RESULTS_DIR, "temperature_scaling_params.json")

OUT_CSV = os.path.join(RESULTS_DIR, "threshold_analysis_cnn_transformer.csv")
OUT_JSON = os.path.join(RESULTS_DIR, "threshold_analysis_cnn_transformer.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]

BATCH = 64
CLIP_X_ABS = 1e3

# Alert-rate operating points
TOP_PCTS = [0.1, 0.5, 1.0, 2.0, 5.0]         # top X% of patients flagged
ALERTS_PER_100 = [0.5, 1, 2, 5, 10]          # alerts per 100 patients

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
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_temperature_params():
    # Returns dict horizon->T
    temps = {hz: 1.0 for hz in HORIZONS}
    if os.path.exists(TEMP_PARAMS):
        with open(TEMP_PARAMS, "r", encoding="utf-8") as f:
            d = json.load(f)
        tmap = d.get("temps", {})
        for hz in HORIZONS:
            if hz in tmap:
                temps[hz] = float(tmap[hz])
        print("✅ Using temperature scaling from:", TEMP_PARAMS)
    else:
        print("⚠️ No temperature params found. Using T=1.0 (uncalibrated).")
    return temps


def precision_recall_f1(y_true, y_pred):
    # y_true, y_pred are 0/1 arrays
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    prec = tp / (tp + fp + 1e-12)
    rec  = tp / (tp + fn + 1e-12)
    f1   = 2 * prec * rec / (prec + rec + 1e-12)
    return float(prec), float(rec), float(f1), tp, fp, fn


def threshold_for_top_pct(scores, top_pct):
    """
    Returns threshold such that approx top_pct% are flagged.
    top_pct=1.0 means top 1% highest scores flagged.
    """
    q = 1.0 - (top_pct / 100.0)
    thr = float(np.quantile(scores, q))
    return thr


def threshold_for_alerts_per_100(scores, alerts_per_100):
    """
    alerts_per_100=1 means 1 alert per 100 patients => top 1% flagged.
    """
    top_pct = float(alerts_per_100)  # 1 per 100 == 1%
    return threshold_for_top_pct(scores, top_pct)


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

# Load model
print("Loading model checkpoint...")
model = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

temps = load_temperature_params()

# Inference -> logits
print("Running inference (batched)...")
use_amp = (DEVICE == "cuda")
all_logits = []
all_true = []

with torch.no_grad():
    for xb, yb in test_dl:
        xb = xb.to(DEVICE, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(xb)  # (B,4)
        all_logits.append(logits.float().cpu().numpy())
        all_true.append(yb.numpy())

logits_all = np.concatenate(all_logits, axis=0)  # (N_test,4)
y_true_all = np.concatenate(all_true, axis=0).astype(int)  # (N_test,4)

print("Computing thresholds + metrics...")

rows = []

for i, hz in enumerate(HORIZONS):
    yt = y_true_all[:, i]
    T = float(temps[hz])
    scores = sigmoid(logits_all[:, i] / T)  # calibrated prob if T!=1

    prev = float(yt.mean())

    # ---- Top % operating points ----
    for pct in TOP_PCTS:
        thr = threshold_for_top_pct(scores, pct)
        yp = (scores >= thr).astype(int)

        prec, rec, f1, tp, fp, fn = precision_recall_f1(yt, yp)
        alert_rate = float(yp.mean() * 100.0)  # percent flagged

        rows.append({
            "model": "cnn_transformer",
            "horizon": hz,
            "mode": "top_pct",
            "setting": float(pct),
            "threshold": thr,
            "test_prevalence": prev,
            "alert_rate_pct": alert_rate,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "T_used": T,
            "n_test": int(len(yt)),
        })

    # ---- Alerts per 100 operating points ----
    for a100 in ALERTS_PER_100:
        thr = threshold_for_alerts_per_100(scores, a100)
        yp = (scores >= thr).astype(int)

        prec, rec, f1, tp, fp, fn = precision_recall_f1(yt, yp)
        alert_rate = float(yp.mean() * 100.0)  # percent flagged

        rows.append({
            "model": "cnn_transformer",
            "horizon": hz,
            "mode": "alerts_per_100",
            "setting": float(a100),
            "threshold": thr,
            "test_prevalence": prev,
            "alert_rate_pct": alert_rate,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "T_used": T,
            "n_test": int(len(yt)),
        })

# Print a compact view (Top 1% only) for quick sanity
print("\nQuick view (Top 1% alert rate per horizon):")
for hz in HORIZONS:
    cand = [r for r in rows if r["horizon"] == hz and r["mode"] == "top_pct" and abs(r["setting"] - 1.0) < 1e-9]
    if cand:
        r = cand[0]
        print(f"{hz:>4} | thr {r['threshold']:.4f} | precision {r['precision']:.4f} | recall {r['recall']:.4f} | alerts {r['alert_rate_pct']:.2f}%")

# Save outputs
cols = [
    "model", "horizon", "mode", "setting", "threshold",
    "test_prevalence", "alert_rate_pct",
    "precision", "recall", "f1",
    "tp", "fp", "fn",
    "T_used", "n_test"
]

write_csv(OUT_CSV, cols, rows)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)

print("\n✅ Saved:", OUT_CSV)
print("✅ Saved:", OUT_JSON)
print("Done.")