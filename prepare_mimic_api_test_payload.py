# prepare_mimic_api_test_payload.py
# Run from: Dataset/src/test
#
# Purpose:
#   Build PAMAP-style JSON payloads for the MIMIC API directly from the RAW
#   packed tensor saved by the feature-engineering pipeline.
#
# Inputs:
#   ../../data/processed/X_5min_24h_values.npz
#   ../../data/processed/X_5min_24h_meta.json
#
# Outputs (saved in SAME DIR as this script):
#   api_test_predict_payload.json
#   api_test_stream_payloads.json
#   api_test_selected_window.json
#
# Optional:
#   Can also POST the payloads to the MIMIC API and save responses locally.
#
# Notes:
#   - Uses RAW MIMIC tensor (not normalized)
#   - Compatible with the revised MIMIC API where normalization happens inside the API
#   - predict payload shape = (288, d_in)
#   - stream payloads = one timestep per request

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Optional HTTP sending
SEND_TO_API = False
if SEND_TO_API:
    import requests


# ==========================================================
# PATHS
# Script runs from: Dataset/src/test
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent                  # src/test
PROJECT_ROOT = BASE_DIR.parents[1]                         # Dataset
PROCESSED = PROJECT_ROOT / "data" / "processed"

# INPUTS
RAW_X = PROCESSED / "X_5min_24h_values.npz"
RAW_META = PROCESSED / "X_5min_24h_meta.json"

# OUTPUTS (same dir as script)
OUT_PREDICT = BASE_DIR / "api_test_predict_payload_MIMIC.json"
OUT_STREAM = BASE_DIR / "api_test_stream_payloads_MIMIC.json"
OUT_INFO = BASE_DIR / "api_test_selected_window_MIMIC.json"


# ==========================================================
# CONFIG
# ==========================================================
PATIENT_INDEX = 120          # change for patient stay
PATIENT_PREFIX = "mimic"
APPLY_TEMPERATURE = True
PERSIST_TO_STREAM_STATE = True

# ==========================================================
# HELPERS
# ==========================================================
def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_raw_tensor(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    obj = np.load(path, allow_pickle=True)

    if "X" not in obj:
        raise KeyError(f"{path} does not contain key 'X'")
    if "stay_id" not in obj:
        raise KeyError(f"{path} does not contain key 'stay_id'")

    X = obj["X"].astype(np.float32)
    stay_ids = obj["stay_id"].astype(np.int64)
    return X, stay_ids


def build_patient_id(stay_id: int, tensor_index: int) -> str:
    return f"{PATIENT_PREFIX}_stay{int(stay_id)}_w{tensor_index}"


def build_predict_payload(sequence_2d: np.ndarray, patient_id: str) -> Dict[str, Any]:
    return {
        "patient_id": patient_id,
        "sequence": sequence_2d.tolist(),
        "apply_temperature": APPLY_TEMPERATURE,
        "persist_to_stream_state": PERSIST_TO_STREAM_STATE,
    }


def build_stream_payloads(sequence_2d: np.ndarray, patient_id: str) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    total_steps = int(sequence_2d.shape[0])

    for t in range(total_steps):
        payloads.append({
            "patient_id": patient_id,
            "timestep": sequence_2d[t].tolist(),
            "run_inference": True,
            "apply_temperature": APPLY_TEMPERATURE,
            "step_number": t + 1,
            "total_steps": total_steps,
            "reset_buffer": t == 0,
        })

    return payloads


def post_json(url: str, payload: dict) -> dict:
    import requests
    r = requests.post(url, json=payload, timeout=300)
    r.raise_for_status()
    return r.json()


# ==========================================================
# MAIN
# ==========================================================
def main():
    print("Loading raw MIMIC tensor...")
    X, stay_ids = load_raw_tensor(RAW_X)
    meta = load_json(RAW_META)

    if X.ndim != 3:
        raise RuntimeError(f"Expected X to be 3D, got shape {X.shape}")

    n, t, f = X.shape
    print("X shape:", X.shape)

    if len(stay_ids) != n:
        raise RuntimeError(
            f"stay_id length mismatch: tensor has {n} rows but stay_id has {len(stay_ids)} entries"
        )

    if PATIENT_INDEX < 0 or PATIENT_INDEX >= n:
        raise IndexError(f"PATIENT_INDEX {PATIENT_INDEX} out of bounds for N={n}")

    seq_len_expected = int(meta.get("timesteps", t))
    feature_dim_expected = int(meta.get("feature_dim", f))
    base_channels = meta.get("base_channels", [])
    layout = meta.get("layout", {})

    if t != seq_len_expected:
        print(f"[WARN] Tensor timesteps = {t}, meta timesteps = {seq_len_expected}")
    if f != feature_dim_expected:
        print(f"[WARN] Tensor feature_dim = {f}, meta feature_dim = {feature_dim_expected}")

    idx = int(PATIENT_INDEX)
    seq = X[idx]
    stay_id = int(stay_ids[idx])
    patient_id = build_patient_id(stay_id, idx)

    # Safe JSON serialization cleanup
    seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    predict_payload = build_predict_payload(seq, patient_id)
    stream_payloads = build_stream_payloads(seq, patient_id)

    selected_info = {
        "selected_tensor_index": idx,
        "patient_id": patient_id,
        "stay_id": stay_id,
        "seq_len": int(seq.shape[0]),
        "feature_dim": int(seq.shape[1]),
        "meta_summary": {
            "timesteps": seq_len_expected,
            "feature_dim": feature_dim_expected,
            "n_base_channels": len(base_channels),
            "layout": layout,
        },
        "generated_files": {
            "predict_payload": str(OUT_PREDICT),
            "stream_payloads": str(OUT_STREAM),
            "selected_info": str(OUT_INFO),
        },
        "how_to_use": [
            "1) POST api_test_predict_payload.json to /mimic/predict",
            "2) Then POST entries from api_test_stream_payloads.json one-by-one to /mimic/stream/update",
            "3) Because both use the same patient_id, the API can continue from the stored 24h window if persist_to_stream_state=true",
        ],
    }

    save_json(OUT_PREDICT, predict_payload)
    save_json(OUT_STREAM, stream_payloads)
    save_json(OUT_INFO, selected_info)

    print("\n✅ Saved:")
    print(" -", OUT_PREDICT)
    print(" -", OUT_STREAM)
    print(" -", OUT_INFO)

    print("\nSelected window:")
    print(json.dumps(selected_info, indent=2))

    # ------------------------------------------------------
    # OPTIONAL: send to API
    # ------------------------------------------------------
    if SEND_TO_API:
        print("\nSending payloads to API...")

        if SEND_FULL_PREDICT:
            print(f"POST {PREDICT_URL}")
            predict_resp = post_json(PREDICT_URL, predict_payload)
            save_json(OUT_PREDICT_RESPONSE, predict_resp)
            print("✅ Saved predict response:", OUT_PREDICT_RESPONSE)

        if SEND_STREAM_UPDATES:
            print(f"POST {STREAM_URL} x {len(stream_payloads)}")
            stream_responses: List[Dict[str, Any]] = []
            for i, payload in enumerate(stream_payloads, start=1):
                resp = post_json(STREAM_URL, payload)
                stream_responses.append(resp)
                if i % 25 == 0 or i == len(stream_payloads):
                    print(f"  sent {i}/{len(stream_payloads)}")
            save_json(OUT_STREAM_RESPONSES, stream_responses)
            print("✅ Saved stream responses:", OUT_STREAM_RESPONSES)


if __name__ == "__main__":
    main()