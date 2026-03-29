from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score


# ==========================================================
# PATHS
# ==========================================================
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED = BASE_DIR / "data" / "processed"
RESULTS_DIR = PROCESSED / "results"
MODELS_DIR = BASE_DIR / "models" / "cnn_transformer"

MODEL_PATH = MODELS_DIR / "cnn_transformer_best.pt"
X_NORM_PATH = PROCESSED / "X_5min_24h_norm_values.npz"
Y_PATH = PROCESSED / "Y_risk_5min_multiH.npz"
SPLIT_PATH = PROCESSED / "splits_patient_level.json"
TEMP_PATH = RESULTS_DIR / "temperature_scaling_params.json"
OUT_PATH = RESULTS_DIR / "rpm_thresholds_mimic.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

HORIZONS = ["6h", "12h", "24h", "48h"]
TARGET_T = 287

# ==========================================================
# OPERATIONAL POLICY
# high   = best F1 threshold
# medium = percentile threshold for earlier warning
#
# These percentiles are on calibrated validation probabilities.
# Higher percentile => stricter threshold.
# ==========================================================
MEDIUM_PERCENTILES = {
    "6h": 0.90,   # top 10%
    "12h": 0.88,  # top 12%
    "24h": 0.85,  # top 15%
    "48h": 0.80,  # top 20%
}

# Keep medium meaningfully below high
MIN_GAP = 0.02

# Simple operational rapid-rise defaults for streaming
DEFAULT_RISK_JUMP = {
    "6h": {"medium": 0.02, "high": 0.05},
    "12h": {"medium": 0.02, "high": 0.05},
    "24h": {"medium": 0.03, "high": 0.07},
    "48h": {"medium": 0.04, "high": 0.08},
}


# ==========================================================
# MODEL
# ==========================================================
class CNNTransformer(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_model: int = 64,
        nhead: int = 4,
        layers: int = 2,
        dropout: float = 0.1,
        n_out: int = 4,
    ):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        z = self.enc(z)
        h = z[:, -1, :]
        return self.head(h)


# ==========================================================
# HELPERS
# ==========================================================
def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_split_indices(splits: dict, split_name: str) -> np.ndarray:
    if "indices" in splits:
        return np.asarray(splits["indices"][split_name], dtype=np.int64)
    return np.asarray(splits[split_name], dtype=np.int64)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def apply_temperature(logits: np.ndarray, temp_map: Dict[str, float]) -> np.ndarray:
    probs = np.zeros_like(logits, dtype=np.float32)
    for i, hz in enumerate(HORIZONS):
        T = float(temp_map.get(hz, 1.0))
        probs[:, i] = sigmoid(logits[:, i] / T)
    return probs


def evaluate_f1_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    candidates = np.unique(np.round(y_prob, 6))
    candidates = np.concatenate(([0.0], candidates, [1.0]))
    candidates = np.unique(candidates)

    best_thr = 0.5
    best_f1 = -1.0

    for thr in candidates:
        y_pred = (y_prob >= thr).astype(np.int32)
        score = f1_score(y_true, y_pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(thr)

    return {"threshold": best_thr, "best_f1": best_f1}


def pick_medium_threshold_from_percentile(y_prob: np.ndarray, hz: str, high_thr: float) -> float:
    q = float(MEDIUM_PERCENTILES[hz])
    medium_thr = float(np.quantile(y_prob, q))

    # Force medium to be below high, with a minimum separation if possible
    if medium_thr >= high_thr:
        medium_thr = max(0.0, high_thr - MIN_GAP)

    return float(medium_thr)


# ==========================================================
# MAIN
# ==========================================================
def main():
    print("Loading validation data...")
    X = np.load(X_NORM_PATH)["X"].astype(np.float32)
    Y = np.load(Y_PATH)["Y"].astype(np.float32)
    splits = load_json(SPLIT_PATH)
    temps = load_json(TEMP_PATH).get("temps", {})

    val_idx = get_split_indices(splits, "val")
    X_val = X[val_idx]
    y_val = Y[val_idx, TARGET_T, :]

    print("Validation samples:", len(X_val))
    print("Input shape:", X_val.shape)

    print("Loading model...")
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

    if "model" in ckpt:
        state_dict = ckpt["model"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        raise RuntimeError("Checkpoint missing 'model' or 'model_state_dict'")

    d_in = X_val.shape[-1]
    cfg = ckpt.get("config", {})

    model = CNNTransformer(
        d_in=d_in,
        d_model=int(cfg.get("d_model", 64)),
        nhead=int(cfg.get("nhead", 4)),
        layers=int(cfg.get("layers", 2)),
        dropout=float(cfg.get("dropout", 0.1)),
        n_out=int(cfg.get("n_out", 4)),
    ).to(DEVICE)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print("Running validation inference...")
    with torch.no_grad():
        xb = torch.from_numpy(X_val).to(DEVICE)
        logits = model(xb).detach().cpu().numpy()

    probs = apply_temperature(logits, temps)

    thresholds: Dict[str, Dict[str, float]] = {}
    summary: Dict[str, Dict[str, float]] = {}

    print("\nSelecting thresholds...")
    print("medium = percentile-based early warning")
    print("high   = best F1")

    for i, hz in enumerate(HORIZONS):
        y_true = y_val[:, i].astype(np.int32)
        y_prob = probs[:, i].astype(np.float32)

        high_info = evaluate_f1_thresholds(y_true, y_prob)
        high_thr = float(high_info["threshold"])
        best_f1 = float(high_info["best_f1"])

        medium_thr = pick_medium_threshold_from_percentile(y_prob, hz, high_thr)

        thresholds[hz] = {
            "medium": medium_thr,
            "high": high_thr,
        }

        summary[hz] = {
            "best_f1": best_f1,
            "medium_percentile": float(MEDIUM_PERCENTILES[hz]),
            "medium": medium_thr,
            "high": high_thr,
            "positive_rate": float(y_true.mean()),
            "prob_p50": float(np.quantile(y_prob, 0.50)),
            "prob_p75": float(np.quantile(y_prob, 0.75)),
            "prob_p90": float(np.quantile(y_prob, 0.90)),
            "prob_p95": float(np.quantile(y_prob, 0.95)),
            "prob_p99": float(np.quantile(y_prob, 0.99)),
        }

        print(
            f"{hz}: medium={medium_thr:.6f} "
            f"(q={MEDIUM_PERCENTILES[hz]:.2f}), "
            f"high={high_thr:.6f} "
            f"(best_f1={best_f1:.4f})"
        )

    out = {
        "source": "MIMIC validation set",
        "target_t": TARGET_T,
        "policy": {
            "medium_threshold": "validation probability percentile",
            "high_threshold": "best F1",
            "medium_percentiles": MEDIUM_PERCENTILES,
            "min_gap": MIN_GAP,
        },
        "thresholds": thresholds,
        "risk_jump": DEFAULT_RISK_JUMP,
        "summary": summary,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()