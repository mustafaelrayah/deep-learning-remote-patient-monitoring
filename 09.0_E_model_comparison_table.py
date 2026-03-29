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
RESULTS_DIR = os.path.join(PROCESSED, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

X_NPZ = os.path.join(PROCESSED, "X_5min_24h_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

BILSTM_CKPT = os.path.join(BASE_DIR, "models", "bilstm", "bilstm_best.pt")
CT_CKPT     = os.path.join(BASE_DIR, "models", "cnn_transformer", "cnn_transformer_best.pt")

OUT_CSV  = os.path.join(RESULTS_DIR, "model_comparison.csv")
OUT_JSON = os.path.join(RESULTS_DIR, "model_comparison.json")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_T = 287
HORIZONS = ["6h", "12h", "24h", "48h"]
BATCH = 64
CLIP_X_ABS = 1e3  # keep consistent with transformer training


# ----------------------------
# Dataset (test only)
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
# Models (must match training)
# ----------------------------
class BiLSTMHead(nn.Module):
    def __init__(self, d_in, hidden=128, layers=2, dropout=0.2, n_heads=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_in, hidden_size=hidden,
            num_layers=layers, dropout=dropout if layers > 1 else 0.0,
            bidirectional=True, batch_first=True
        )
        self.fc = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_heads)
        )

    def forward(self, x):
        out, _ = self.lstm(x)     # (B,T,2H)
        h = out[:, -1, :]         # last timestep
        return self.fc(h)         # (B,4)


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
# Helpers
# ----------------------------
def load_xy_split():
    X = np.load(X_NPZ, allow_pickle=True)["X"].astype(np.float32)
    Y = np.load(Y_NPZ, allow_pickle=True)["Y"].astype(np.float32)

    # sanitize (same logic used for training/eval)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

    # clamp for stability (harmless for bilstm, important for transformer)
    X = np.clip(X, -CLIP_X_ABS, CLIP_X_ABS)

    with open(SPLIT, "r", encoding="utf-8") as f:
        split = json.load(f)
    test_idx = np.array(split["indices"]["test"], dtype=np.int64)

    return X, Y, test_idx


def batched_predict(model: nn.Module, test_dl: DataLoader) -> np.ndarray:
    model.eval()
    all_probs = []
    use_amp = (DEVICE == "cuda")

    with torch.no_grad():
        for xb, _ in test_dl:
            xb = xb.to(DEVICE, non_blocking=True)
            # optional AMP (safe for inference)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(xb)
                probs = torch.sigmoid(logits)
            all_probs.append(probs.float().cpu().numpy())

    return np.concatenate(all_probs, axis=0)  # (N_test,4)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray):
    rows = []
    for i, hz in enumerate(HORIZONS):
        yt = y_true[:, i]
        yp = y_prob[:, i]

        prev = float(yt.mean())

        # Edge case: if only one class present, metrics undefined
        if yt.max() == yt.min():
            rows.append({
                "horizon": hz,
                "prevalence": prev,
                "auroc": None,
                "auprc": None,
                "lift_auprc_over_prev": None,
            })
            continue

        auroc = float(roc_auc_score(yt, yp))
        auprc = float(average_precision_score(yt, yp))
        lift = float(auprc / (prev + 1e-12))

        rows.append({
            "horizon": hz,
            "prevalence": prev,
            "auroc": auroc,
            "auprc": auprc,
            "lift_auprc_over_prev": lift,
        })
    return rows


def write_csv(path, rows):
    # minimal csv writer (no pandas dependency)
    cols = ["model", "horizon", "prevalence", "auroc", "auprc", "lift_auprc_over_prev"]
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
# Main
# ----------------------------
print("Loading X/Y + test split...")
X, Y, test_idx = load_xy_split()
print("Test samples:", len(test_idx))

test_ds = TestSeqDataset(X, Y, test_idx)
test_dl = DataLoader(
    test_ds,
    batch_size=BATCH,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE == "cuda"),
)

y_true = Y[test_idx, TARGET_T, :].astype(np.float32)

results_all = []

# ---- BiLSTM ----
print("\nEvaluating BiLSTM...")
bilstm = BiLSTMHead(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(BILSTM_CKPT, map_location=DEVICE)
bilstm.load_state_dict(ckpt["model"])
bilstm_probs = batched_predict(bilstm, test_dl)
bilstm_rows = compute_metrics(y_true, bilstm_probs)
for r in bilstm_rows:
    r["model"] = "bilstm"
results_all.extend(bilstm_rows)

# ---- CNN+Transformer ----
print("\nEvaluating CNN+Transformer...")
ct = CNNTransformer(d_in=X.shape[2]).to(DEVICE)
ckpt = torch.load(CT_CKPT, map_location=DEVICE)
ct.load_state_dict(ckpt["model"])
ct_probs = batched_predict(ct, test_dl)
ct_rows = compute_metrics(y_true, ct_probs)
for r in ct_rows:
    r["model"] = "cnn_transformer"
results_all.extend(ct_rows)

# Print summary to console
print("\nComparison (test set):")
for r in results_all:
    hz = r["horizon"]
    m = r["model"]
    prev = r["prevalence"]
    auroc = r["auroc"]
    auprc = r["auprc"]
    lift = r["lift_auprc_over_prev"]
    if auroc is None:
        print(f"{m:>15} | {hz:>4} | prev {prev:.4f} | AUROC N/A | AUPRC N/A | lift N/A")
    else:
        print(f"{m:>15} | {hz:>4} | prev {prev:.4f} | AUROC {auroc:.4f} | AUPRC {auprc:.4f} | lift {lift:.1f}x")

# Save files
write_csv(OUT_CSV, results_all)
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results_all, f, indent=2)

print("\n✅ Saved:", OUT_CSV)
print("✅ Saved:", OUT_JSON)