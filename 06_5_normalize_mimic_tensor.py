# 06_5_normalize_mimic_tensor.py
# Run from: Dataset/src/features
#
# Purpose:
#   Normalize MIMIC-IV 5-min tensor AFTER patient split (#06) and BEFORE model training.
#
# What it does:
#   1) Loads raw tensor + metadata
#   2) Loads patient-level split file from #06
#   3) Detects value / mask / delta channel layout from meta
#   4) Applies physiological clipping to observed value channels only
#   5) Computes train-only mean/std using observed values only
#   6) Z-score normalizes value channels
#   7) Sets missing value positions back to 0.0 after normalization
#   8) Leaves mask and delta unchanged
#   9) Saves normalized tensor + normalization params + updated meta

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


# ==========================================================
# PATHS (running from Dataset/src/features)
# ==========================================================
PROCESSED = Path("../../data/processed")

RAW_X = PROCESSED / "X_5min_24h_values.npz"
RAW_META = PROCESSED / "X_5min_24h_meta.json"
SPLIT_JSON = PROCESSED / "splits_patient_level.json"

OUT_X = PROCESSED / "X_5min_24h_norm_values.npz"
OUT_META = PROCESSED / "X_5min_24h_norm_meta.json"
OUT_PARAMS = PROCESSED / "normalization_params.json"


# ==========================================================
# CONFIG
# ==========================================================
EPS = 1e-6
CLIP_Z_MIN = -5.0
CLIP_Z_MAX = 5.0
USE_PHYSIOLOGICAL_CLIPPING = True


# ==========================================================
# PHYSIOLOGICAL RANGES
# Matching is done by substring against base channel names.
# Example base channel names:
#   heart_rate_mean, heart_rate_min, heart_rate_max, heart_rate_last
#   map_mean, spo2_last, temp_mean, creatinine_max, etc.
# ==========================================================
PHYSIO_RANGES: Dict[str, Tuple[float, float]] = {
    "heart_rate": (30.0, 220.0),
    "hr": (30.0, 220.0),

    "resp_rate": (5.0, 60.0),
    "respiratory_rate": (5.0, 60.0),
    "rr": (5.0, 60.0),

    "map": (30.0, 200.0),
    "sbp": (40.0, 260.0),
    "dbp": (20.0, 180.0),
    "blood_pressure_mean": (30.0, 200.0),

    "spo2": (50.0, 100.0),
    "o2sat": (50.0, 100.0),
    "oxygen_saturation": (50.0, 100.0),

    "temp": (33.0, 42.0),
    "temperature": (33.0, 42.0),

    "glucose": (20.0, 600.0),
    "lactate": (0.1, 30.0),
    "ph": (6.8, 7.8),

    "creatinine": (0.1, 20.0),
    "bun": (1.0, 250.0),
    "bilirubin": (0.1, 60.0),

    "platelet": (1.0, 2000.0),
    "wbc": (0.1, 300.0),
    "hemoglobin": (1.0, 25.0),
    "hematocrit": (5.0, 80.0),

    "potassium": (1.0, 10.0),
    "sodium": (110.0, 180.0),
    "chloride": (70.0, 140.0),
    "bicarbonate": (5.0, 60.0),
    "co2": (5.0, 60.0),

    "calcium": (1.0, 20.0),
    "magnesium": (0.5, 10.0),
    "phosphate": (0.2, 15.0),

    "alt": (1.0, 5000.0),
    "ast": (1.0, 5000.0),
    "alp": (1.0, 3000.0),

    "inr": (0.5, 20.0),
    "pt": (5.0, 120.0),
    "ptt": (10.0, 200.0),

    "weight": (20.0, 300.0),
    "bmi": (8.0, 100.0),
}


# ==========================================================
# HELPERS
# ==========================================================
def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_npz_array(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    obj = np.load(path)
    if "X" not in obj:
        raise KeyError(f"{path} does not contain key 'X'")
    return obj["X"]


def resolve_split_indices(split_obj: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Supports both:
      1) top-level keys like:
         train_idx / val_idx / test_idx
         train_indices / val_indices / test_indices
         train / val / test

      2) nested under split_obj["indices"] like:
         indices -> train / val / test
         indices -> train_idx / val_idx / test_idx
         indices -> train_indices / val_indices / test_indices
    """
    candidate_groups = [
        ("train_idx", "val_idx", "test_idx"),
        ("train_indices", "val_indices", "test_indices"),
        ("train", "val", "test"),
    ]

    # Case 1: top-level
    for tk, vk, sk in candidate_groups:
        if tk in split_obj and vk in split_obj and sk in split_obj:
            return (
                np.asarray(split_obj[tk], dtype=np.int64),
                np.asarray(split_obj[vk], dtype=np.int64),
                np.asarray(split_obj[sk], dtype=np.int64),
            )

    # Case 2: nested under "indices"
    if "indices" in split_obj and isinstance(split_obj["indices"], dict):
        idx_obj = split_obj["indices"]

        for tk, vk, sk in candidate_groups:
            if tk in idx_obj and vk in idx_obj and sk in idx_obj:
                return (
                    np.asarray(idx_obj[tk], dtype=np.int64),
                    np.asarray(idx_obj[vk], dtype=np.int64),
                    np.asarray(idx_obj[sk], dtype=np.int64),
                )

    raise KeyError(
        "Could not find recognized split keys in splits_patient_level.json.\n"
        f"Top-level keys: {list(split_obj.keys())}\n"
        f"indices keys: {list(split_obj.get('indices', {}).keys()) if isinstance(split_obj.get('indices'), dict) else 'N/A'}"
    )


def resolve_layout(meta: dict, feature_dim: int) -> Tuple[int, int, int, int, int, int, List[str]]:
    """
    Returns:
      v0, v1, m0, m1, d0, d1, base_channels
    """
    base_channels = meta.get("base_channels")
    if not isinstance(base_channels, list) or len(base_channels) == 0:
        raise RuntimeError("Meta file must contain a non-empty 'base_channels' list.")

    f_base = len(base_channels)
    expected_dim = f_base * 3

    if feature_dim != expected_dim:
        raise RuntimeError(
            f"Tensor feature dim mismatch: got {feature_dim}, expected {expected_dim} "
            f"from len(base_channels)={f_base}."
        )

    layout = meta.get("layout", {})
    values_range = layout.get("values", [0, f_base - 1])
    mask_range = layout.get("mask", [f_base, 2 * f_base - 1])
    delta_range = layout.get("delta", [2 * f_base, 3 * f_base - 1])

    v0, v1 = int(values_range[0]), int(values_range[1])
    m0, m1 = int(mask_range[0]), int(mask_range[1])
    d0, d1 = int(delta_range[0]), int(delta_range[1])

    return v0, v1, m0, m1, d0, d1, base_channels


def find_physiological_range(channel_name: str) -> Optional[Tuple[float, float]]:
    """
    Match by substring against channel names.
    """
    name = channel_name.lower()

    # longer keys first to reduce accidental matches
    for k in sorted(PHYSIO_RANGES.keys(), key=len, reverse=True):
        if k in name:
            return PHYSIO_RANGES[k]

    return None


def physiological_clip(
    values: np.ndarray,
    mask: np.ndarray,
    base_channels: List[str],
) -> np.ndarray:
    """
    Clip observed values only.
    values: (N, T, F_base)
    mask:   (N, T, F_base)
    """
    out = values.copy()

    for j, ch in enumerate(base_channels):
        bounds = find_physiological_range(ch)
        if bounds is None:
            continue

        lo, hi = bounds
        observed = mask[:, :, j] > 0.5
        if np.any(observed):
            out[:, :, j][observed] = np.clip(out[:, :, j][observed], lo, hi)

    return out


def compute_train_stats_observed_only(
    train_values: np.ndarray,
    train_mask: np.ndarray,
    base_channels: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean/std per feature using TRAIN set only and only observed values.
    """
    f_base = train_values.shape[-1]
    means = np.zeros(f_base, dtype=np.float32)
    stds = np.ones(f_base, dtype=np.float32)

    for j in range(f_base):
        observed = train_mask[:, :, j] > 0.5
        vals = train_values[:, :, j][observed]

        if vals.size == 0:
            means[j] = 0.0
            stds[j] = 1.0
            print(f"[WARN] No observed training values for '{base_channels[j]}'. Using mean=0, std=1.")
            continue

        mu = float(np.mean(vals))
        sd = float(np.std(vals))

        if (not np.isfinite(sd)) or sd < EPS:
            sd = 1.0

        means[j] = mu
        stds[j] = sd

    return means, stds


def apply_zscore_normalization(
    values: np.ndarray,
    mask: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """
    Normalize value channels, clip z-scores, and set missing positions back to 0.0.
    """
    out = (values - means.reshape(1, 1, -1)) / stds.reshape(1, 1, -1)
    out = np.clip(out, CLIP_Z_MIN, CLIP_Z_MAX)

    missing = mask < 0.5
    out[missing] = 0.0

    return out.astype(np.float32)


# ==========================================================
# MAIN
# ==========================================================
def main():
    print("Loading raw tensor...")
    X = load_npz_array(RAW_X).astype(np.float32)
    meta = load_json(RAW_META)
    split_obj = load_json(SPLIT_JSON)

    if X.ndim != 3:
        raise RuntimeError(f"Expected X to have shape (N, T, F), got {X.shape}")

    n, t, f = X.shape
    print(f"Raw X shape: {X.shape}")
    print("Top-level split keys:", list(split_obj.keys()))
    if "indices" in split_obj and isinstance(split_obj["indices"], dict):
        print("Nested indices keys:", list(split_obj["indices"].keys()))

    train_idx, val_idx, test_idx = resolve_split_indices(split_obj)

    print(f"Train/Val/Test sizes: {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")

    # Bounds sanity
    for name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        if idx.size == 0:
            raise RuntimeError(f"{name} split is empty.")
        if np.min(idx) < 0 or np.max(idx) >= n:
            raise RuntimeError(
                f"{name} indices out of bounds. "
                f"Min={np.min(idx)}, Max={np.max(idx)}, N={n}"
            )

    v0, v1, m0, m1, d0, d1, base_channels = resolve_layout(meta, f)
    f_base = len(base_channels)

    print(f"Detected base channels: {f_base}")
    print(f"Value range: {v0}:{v1}")
    print(f"Mask range : {m0}:{m1}")
    print(f"Delta range: {d0}:{d1}")

    X_values = X[:, :, v0:v1 + 1].copy()
    X_mask = X[:, :, m0:m1 + 1].copy()
    X_delta = X[:, :, d0:d1 + 1].copy()

    if X_values.shape[-1] != f_base or X_mask.shape[-1] != f_base or X_delta.shape[-1] != f_base:
        raise RuntimeError("Layout mismatch between values/mask/delta and base_channels.")

    # ------------------------------------------------------
    # Physiological clipping
    # ------------------------------------------------------
    if USE_PHYSIOLOGICAL_CLIPPING:
        print("Applying physiological clipping...")
        X_values = physiological_clip(X_values, X_mask, base_channels)

    # ------------------------------------------------------
    # Train-only stats
    # ------------------------------------------------------
    print("Computing train-only normalization statistics...")
    train_values = X_values[train_idx]
    train_mask = X_mask[train_idx]

    means, stds = compute_train_stats_observed_only(
        train_values=train_values,
        train_mask=train_mask,
        base_channels=base_channels,
    )

    # ------------------------------------------------------
    # Normalize all splits using train stats
    # ------------------------------------------------------
    print("Applying z-score normalization...")
    X_values_norm = apply_zscore_normalization(
        values=X_values,
        mask=X_mask,
        means=means,
        stds=stds,
    )

    # Reassemble tensor
    X_norm = X.copy()
    X_norm[:, :, v0:v1 + 1] = X_values_norm
    X_norm[:, :, m0:m1 + 1] = X_mask
    X_norm[:, :, d0:d1 + 1] = X_delta

    # ------------------------------------------------------
    # Save normalized tensor
    # ------------------------------------------------------
    OUT_X.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_X, X=X_norm.astype(np.float32))

    # ------------------------------------------------------
    # Save normalization params
    # ------------------------------------------------------
    feature_stats = []
    for j, ch in enumerate(base_channels):
        bounds = find_physiological_range(ch)
        feature_stats.append({
            "channel": ch,
            "mean": float(means[j]),
            "std": float(stds[j]),
            "physio_range": list(bounds) if bounds is not None else None,
        })

    norm_params = {
        "method": "physiological_clip_then_train_only_zscore",
        "raw_tensor": str(RAW_X),
        "split_file": str(SPLIT_JSON),
        "meta_file": str(RAW_META),
        "output_tensor": str(OUT_X),
        "clip_z_min": CLIP_Z_MIN,
        "clip_z_max": CLIP_Z_MAX,
        "used_physiological_clipping": USE_PHYSIOLOGICAL_CLIPPING,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "test_size": int(len(test_idx)),
        "value_range": [v0, v1],
        "mask_range": [m0, m1],
        "delta_range": [d0, d1],
        "feature_stats": feature_stats,
    }
    save_json(OUT_PARAMS, norm_params)

    # ------------------------------------------------------
    # Save updated meta
    # ------------------------------------------------------
    norm_meta = dict(meta)
    norm_meta["normalized"] = True
    norm_meta["normalization_method"] = "physiological_clip_then_train_only_zscore"
    norm_meta["normalization_params_file"] = str(OUT_PARAMS)
    norm_meta["normalized_tensor_file"] = str(OUT_X)
    save_json(OUT_META, norm_meta)

    print(f"✅ Saved normalized tensor: {OUT_X}")
    print(f"✅ Saved normalization params: {OUT_PARAMS}")
    print(f"✅ Saved normalized meta: {OUT_META}")
    print("Done.")


if __name__ == "__main__":
    main()