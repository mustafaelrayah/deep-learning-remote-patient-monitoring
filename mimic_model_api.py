from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Literal

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ==========================================================
# PATHS / CONFIG
# ==========================================================
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED = BASE_DIR / "data" / "processed"
RESULTS_DIR = PROCESSED / "results"

MODEL_PATH = Path(
    os.getenv(
        "MIMIC_MODEL_PATH",
        BASE_DIR / "models" / "cnn_transformer" / "cnn_transformer_best.pt",
    )
)

RAW_META_PATH = Path(
    os.getenv(
        "MIMIC_RAW_META_PATH",
        PROCESSED / "X_5min_24h_meta.json",
    )
)

NORM_PARAMS_PATH = Path(
    os.getenv(
        "MIMIC_NORM_PARAMS_PATH",
        PROCESSED / "normalization_params.json",
    )
)

TEMP_PATH = Path(
    os.getenv(
        "MIMIC_TEMP_PATH",
        RESULTS_DIR / "temperature_scaling_params.json",
    )
)

THRESHOLD_PATH = Path(
    os.getenv(
        "MIMIC_THRESHOLD_PATH",
        RESULTS_DIR / "rpm_thresholds_mimic.json",
    )
)

STREAM_LOG_PATH = Path(
    os.getenv(
        "MIMIC_STREAM_LOG_PATH",
        RESULTS_DIR / "mimic_stream_predictions.jsonl",
    )
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEQ_LEN = int(os.getenv("MIMIC_SEQ_LEN", "288"))
TARGET_T = SEQ_LEN - 1
HORIZONS = ["6h", "12h", "24h", "48h"]
CLIP_X_ABS = float(os.getenv("MIMIC_CLIP_X_ABS", "1000.0"))

ALLOW_PARTIAL_INFERENCE = os.getenv("MIMIC_ALLOW_PARTIAL_INFERENCE", "true").lower() == "true"
BUFFER_INIT_MODE = os.getenv("MIMIC_BUFFER_INIT_MODE", "zeros").lower()  # zeros | repeat_first


# ==========================================================
# DEFAULT THRESHOLDS
# ==========================================================
DEFAULT_THRESHOLDS = {
    "6h": {"medium": 0.012, "high": 0.0243},
    "12h": {"medium": 0.028, "high": 0.0564},
    "24h": {"medium": 0.120, "high": 0.2394},
    "48h": {"medium": 0.255, "high": 0.5104},
}

DEFAULT_RISK_JUMP = {
    "6h": {"medium": 0.01, "high": 0.03},
    "12h": {"medium": 0.02, "high": 0.05},
    "24h": {"medium": 0.03, "high": 0.08},
    "48h": {"medium": 0.04, "high": 0.10},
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
# REQUEST / RESPONSE SCHEMAS
# ==========================================================
class MimicPredictRequest(BaseModel):
    patient_id: Optional[str] = None
    sequence: List[List[float]] = Field(
        ...,
        description="Raw MIMIC tensor sequence with shape (288, d_in) containing values+mask+delta.",
    )
    apply_temperature: bool = True
    persist_to_stream_state: bool = False


class MimicStreamUpdateRequest(BaseModel):
    patient_id: str
    timestep: List[float] = Field(
        ...,
        description="Raw MIMIC timestep with length d_in containing values+mask+delta.",
    )
    run_inference: bool = True
    apply_temperature: bool = True
    step_number: Optional[int] = None
    total_steps: Optional[int] = None
    reset_buffer: bool = False


class DecisionBand(BaseModel):
    level: Literal["LOW", "MEDIUM", "HIGH"]
    threshold_medium: float
    threshold_high: float
    rapid_rise: bool
    delta_from_previous: Optional[float] = None


class MimicPredictResponse(BaseModel):
    patient_id: Optional[str] = None
    risk: Dict[str, float]
    decision: Dict[str, DecisionBand]
    triggered: List[str]
    recommended_action: str
    prediction_stage: str
    model_name: str
    input_shape: List[int]
    context_mode: str
    temperature_applied: bool


class MimicStreamStateResponse(BaseModel):
    patient_id: str
    steps_filled: int
    ready_for_full_window: bool
    prediction_stage: str
    risk: Optional[Dict[str, float]] = None
    decision: Optional[Dict[str, str]] = None
    recommended_action: Optional[str] = None
    model_name: str


# ==========================================================
# APP STATE
# ==========================================================
app = FastAPI(
    title="MIMIC CNN+Transformer API",
    version="3.0.0",
    description=(
        "MIMIC-only API with full 24h and rolling modes. "
        "Accepts RAW MIMIC values+mask+delta tensors, normalizes internally, "
        "and returns risk + LOW/MEDIUM/HIGH decisions."
    ),
)

model: Optional[nn.Module] = None
feature_dim: Optional[int] = None
temperature_map: Dict[str, float] = {}
thresholds_map: Dict[str, Dict[str, float]] = {}
risk_jump_map: Dict[str, Dict[str, float]] = {}
model_name = "mimic_cnn_transformer"

base_channels: List[str] = []
layout_values: List[int] = []
layout_mask: List[int] = []
layout_delta: List[int] = []

clip_z_min: float = -5.0
clip_z_max: float = 5.0
feature_means: Optional[np.ndarray] = None
feature_stds: Optional[np.ndarray] = None
feature_physio_ranges: Dict[str, Optional[Tuple[float, float]]] = {}


# ==========================================================
# HELPERS
# ==========================================================
def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def infer_feature_dim_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> int:
    key = "conv.0.weight"
    if key not in state_dict:
        raise RuntimeError(f"Could not infer input dim. Missing key '{key}' in checkpoint.")
    w = state_dict[key]
    if w.ndim != 3:
        raise RuntimeError(f"Unexpected shape for {key}: {tuple(w.shape)}")
    return int(w.shape[1])


def load_temperature_params() -> Dict[str, float]:
    temps = {hz: 1.0 for hz in HORIZONS}
    if TEMP_PATH.exists():
        d = load_json(TEMP_PATH)
        tmap = d.get("temps", {})
        for hz in HORIZONS:
            if hz in tmap:
                temps[hz] = float(tmap[hz])
    return temps


def validate_full_sequence(sequence: List[List[float]]) -> np.ndarray:
    if feature_dim is None:
        raise RuntimeError("App not initialized correctly.")

    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2:
        raise HTTPException(status_code=400, detail=f"sequence must be 2D, got shape {arr.shape}")
    if arr.shape != (SEQ_LEN, feature_dim):
        raise HTTPException(
            status_code=400,
            detail=f"Expected sequence shape ({SEQ_LEN}, {feature_dim}), got {tuple(arr.shape)}",
        )

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -CLIP_X_ABS, CLIP_X_ABS)
    return arr.astype(np.float32)


def validate_timestep(timestep: List[float]) -> np.ndarray:
    if feature_dim is None:
        raise RuntimeError("App not initialized correctly.")

    arr = np.asarray(timestep, dtype=np.float32)
    if arr.ndim != 1:
        raise HTTPException(status_code=400, detail=f"timestep must be 1D, got shape {arr.shape}")
    if arr.shape[0] != feature_dim:
        raise HTTPException(
            status_code=400,
            detail=f"Expected timestep length {feature_dim}, got {arr.shape[0]}",
        )

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, -CLIP_X_ABS, CLIP_X_ABS)
    return arr.astype(np.float32)


def apply_temperature(logits: np.ndarray, enabled: bool = True) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for i, hz in enumerate(HORIZONS):
        T = float(temperature_map.get(hz, 1.0)) if enabled else 1.0
        prob = float(sigmoid_np(np.array([logits[i] / T], dtype=np.float32))[0])
        out[hz] = prob
    return out


def choose_level(prob: float, hz: str, previous_prob: Optional[float] = None) -> DecisionBand:
    t_med = float(thresholds_map[hz]["medium"])
    t_high = float(thresholds_map[hz]["high"])

    delta = None
    rapid_rise = False
    level = "LOW"

    if prob >= t_high:
        level = "HIGH"
    elif prob >= t_med:
        level = "MEDIUM"

    if previous_prob is not None:
        delta = float(prob - previous_prob)
        jump_med = float(risk_jump_map[hz]["medium"])
        jump_high = float(risk_jump_map[hz]["high"])

        if delta >= jump_high:
            rapid_rise = True
            level = "HIGH"
        elif delta >= jump_med and level == "LOW":
            rapid_rise = True
            level = "MEDIUM"

    return DecisionBand(
        level=level,
        threshold_medium=t_med,
        threshold_high=t_high,
        rapid_rise=rapid_rise,
        delta_from_previous=delta,
    )


def summarize_action(decisions: Dict[str, DecisionBand]) -> str:
    any_high = any(v.level == "HIGH" for v in decisions.values())
    any_medium = any(v.level == "MEDIUM" for v in decisions.values())

    if any_high:
        return "ESCALATE_IMMEDIATELY"
    if any_medium:
        return "REVIEW_AND_MONITOR"
    return "CONTINUE_MONITORING"


def prediction_stage_from_steps(steps: int) -> str:
    if steps < 24:
        return "very_early"
    if steps < 96:
        return "early"
    if steps < 192:
        return "partial_window"
    if steps < SEQ_LEN:
        return "near_full_window"
    return "full_window"


def append_stream_log(record: dict) -> None:
    STREAM_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STREAM_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ==========================================================
# NORMALIZATION
# ==========================================================
def normalize_mimic_tensor(raw_x: np.ndarray) -> np.ndarray:
    global feature_means, feature_stds

    if feature_means is None or feature_stds is None:
        raise RuntimeError("Normalization parameters not initialized.")

    was_2d = False
    if raw_x.ndim == 2:
        raw_x = raw_x[None, :, :]
        was_2d = True

    if raw_x.ndim != 3:
        raise ValueError(f"Expected 2D or 3D raw_x, got shape {raw_x.shape}")

    v0, v1 = layout_values
    m0, m1 = layout_mask
    d0, d1 = layout_delta

    values = raw_x[:, :, v0:v1 + 1].copy().astype(np.float32)
    mask = raw_x[:, :, m0:m1 + 1].copy().astype(np.float32)
    delta = raw_x[:, :, d0:d1 + 1].copy().astype(np.float32)

    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0)
    delta = np.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

    mask = (mask > 0.5).astype(np.float32)

    for j, ch in enumerate(base_channels):
        bounds = feature_physio_ranges.get(ch)
        if bounds is None:
            continue
        lo, hi = bounds
        observed = mask[:, :, j] > 0.5
        if np.any(observed):
            values[:, :, j][observed] = np.clip(values[:, :, j][observed], lo, hi)

    out_values = (values - feature_means.reshape(1, 1, -1)) / feature_stds.reshape(1, 1, -1)
    out_values = np.clip(out_values, clip_z_min, clip_z_max)

    missing = mask < 0.5
    out_values[missing] = 0.0

    out = raw_x.copy().astype(np.float32)
    out[:, :, v0:v1 + 1] = out_values.astype(np.float32)
    out[:, :, m0:m1 + 1] = mask.astype(np.float32)
    out[:, :, d0:d1 + 1] = delta.astype(np.float32)

    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    if was_2d:
        return out[0]
    return out


def run_model_on_raw_sequence(raw_x_np: np.ndarray, apply_temp: bool = True) -> Dict[str, float]:
    if model is None:
        raise RuntimeError("Model is not loaded.")

    x_norm = normalize_mimic_tensor(raw_x_np)
    xb = torch.from_numpy(x_norm.astype(np.float32)).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(xb)
        logits_np = logits.detach().cpu().numpy()[0]

    return apply_temperature(logits_np, enabled=apply_temp)


# ==========================================================
# BUFFER STORE
# ==========================================================
class MimicBufferStore:
    def __init__(self, seq_len: int, feature_dim: int):
        self.seq_len = seq_len
        self.feature_dim = feature_dim
        self._lock = threading.Lock()
        self._store: Dict[str, dict] = {}

    def _make_zero_buffer(self) -> np.ndarray:
        return np.zeros((self.seq_len, self.feature_dim), dtype=np.float32)

    def _make_repeat_first_buffer(self, first_timestep: np.ndarray) -> np.ndarray:
        return np.tile(first_timestep[None, :], (self.seq_len, 1)).astype(np.float32)

    def reset(self, patient_id: str) -> None:
        with self._lock:
            self._store[patient_id] = {
                "buffer": self._make_zero_buffer(),
                "steps_filled": 0,
                "last_risk": None,
                "initialized_with_first": False,
            }

    def _get_or_create_unsafe(self, patient_id: str) -> dict:
        if patient_id not in self._store:
            self._store[patient_id] = {
                "buffer": self._make_zero_buffer(),
                "steps_filled": 0,
                "last_risk": None,
                "initialized_with_first": False,
            }
        return self._store[patient_id]

    def state(self, patient_id: str) -> dict:
        with self._lock:
            state = self._get_or_create_unsafe(patient_id)
            return {
                "steps_filled": state["steps_filled"],
                "last_risk": None if state["last_risk"] is None else dict(state["last_risk"]),
            }

    def set_last_risk(self, patient_id: str, risk: Dict[str, float]) -> None:
        with self._lock:
            state = self._get_or_create_unsafe(patient_id)
            state["last_risk"] = dict(risk)

    def set_full_buffer(
        self,
        patient_id: str,
        sequence: np.ndarray,
        last_risk: Optional[Dict[str, float]] = None,
    ) -> None:
        if sequence.shape != (self.seq_len, self.feature_dim):
            raise ValueError(
                f"Expected sequence shape ({self.seq_len}, {self.feature_dim}), got {sequence.shape}"
            )

        with self._lock:
            self._store[patient_id] = {
                "buffer": sequence.astype(np.float32).copy(),
                "steps_filled": self.seq_len,
                "last_risk": None if last_risk is None else dict(last_risk),
                "initialized_with_first": True,
            }

    def update(self, patient_id: str, timestep: np.ndarray) -> dict:
        with self._lock:
            state = self._get_or_create_unsafe(patient_id)

            if BUFFER_INIT_MODE == "repeat_first" and not state["initialized_with_first"] and state["steps_filled"] == 0:
                state["buffer"] = self._make_repeat_first_buffer(timestep)
                state["steps_filled"] = 1
                state["initialized_with_first"] = True
            else:
                buf = state["buffer"]
                buf[:-1] = buf[1:]
                buf[-1] = timestep.astype(np.float32)
                state["steps_filled"] = min(state["steps_filled"] + 1, self.seq_len)
                state["initialized_with_first"] = True

            return {
                "buffer": state["buffer"].copy(),
                "steps_filled": state["steps_filled"],
                "last_risk": None if state["last_risk"] is None else dict(state["last_risk"]),
            }


buffer_store: Optional[MimicBufferStore] = None


# ==========================================================
# STARTUP
# ==========================================================
@app.on_event("startup")
def startup_event() -> None:
    global model, feature_dim, temperature_map, buffer_store
    global thresholds_map, risk_jump_map
    global base_channels, layout_values, layout_mask, layout_delta
    global clip_z_min, clip_z_max, feature_means, feature_stds, feature_physio_ranges

    raw_meta = load_json(RAW_META_PATH)
    base_channels = raw_meta["base_channels"]
    feature_dim = int(raw_meta["feature_dim"])
    layout_values = list(raw_meta["layout"]["values"])
    layout_mask = list(raw_meta["layout"]["mask"])
    layout_delta = list(raw_meta["layout"]["delta"])

    norm_params = load_json(NORM_PARAMS_PATH)
    clip_z_min = float(norm_params.get("clip_z_min", -5.0))
    clip_z_max = float(norm_params.get("clip_z_max", 5.0))

    stats = norm_params.get("feature_stats", [])
    if not isinstance(stats, list) or len(stats) != len(base_channels):
        raise RuntimeError(
            f"Normalization feature_stats mismatch: expected {len(base_channels)}, got {len(stats)}"
        )

    means = []
    stds = []
    physio = {}

    for item in stats:
        ch = str(item["channel"])
        means.append(float(item["mean"]))
        sd = float(item["std"])
        stds.append(sd if np.isfinite(sd) and sd > 1e-6 else 1.0)

        pr = item.get("physio_range")
        if pr is None:
            physio[ch] = None
        else:
            physio[ch] = (float(pr[0]), float(pr[1]))

    feature_means = np.asarray(means, dtype=np.float32)
    feature_stds = np.asarray(stds, dtype=np.float32)
    feature_physio_ranges = physio

    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)

    if "model" in ckpt:
        state_dict = ckpt["model"]
    elif "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    else:
        raise RuntimeError("Checkpoint missing 'model' or 'model_state_dict'")

    inferred_d_in = infer_feature_dim_from_state_dict(state_dict)
    if inferred_d_in != feature_dim:
        raise RuntimeError(
            f"Model/input mismatch: checkpoint expects d_in={inferred_d_in}, "
            f"but meta says feature_dim={feature_dim}"
        )

    cfg = ckpt.get("config", {})
    d_model = int(cfg.get("d_model", 64))
    nhead = int(cfg.get("nhead", 4))
    layers = int(cfg.get("layers", 2))
    dropout = float(cfg.get("dropout", 0.1))
    n_out = int(cfg.get("n_out", 4))

    model = CNNTransformer(
        d_in=feature_dim,
        d_model=d_model,
        nhead=nhead,
        layers=layers,
        dropout=dropout,
        n_out=n_out,
    ).to(DEVICE)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    temperature_map = load_temperature_params()

    if THRESHOLD_PATH.exists():
        d = load_json(THRESHOLD_PATH)
        thresholds_map = d.get("thresholds", DEFAULT_THRESHOLDS)
        risk_jump_map = d.get("risk_jump", DEFAULT_RISK_JUMP)
    else:
        thresholds_map = DEFAULT_THRESHOLDS
        risk_jump_map = DEFAULT_RISK_JUMP

    buffer_store = MimicBufferStore(seq_len=SEQ_LEN, feature_dim=feature_dim)

    print("✅ MIMIC API started")
    print("Device:", DEVICE)
    print("Model:", MODEL_PATH)
    print("Raw meta:", RAW_META_PATH)
    print("Norm params:", NORM_PARAMS_PATH)
    print("Feature dim:", feature_dim)
    print("Seq len:", SEQ_LEN)
    print("Temperatures:", temperature_map)
    print("Thresholds:", thresholds_map)
    print("Allow partial inference:", ALLOW_PARTIAL_INFERENCE)
    print("Buffer init mode:", BUFFER_INIT_MODE)


# ==========================================================
# ROOT / HEALTH
# ==========================================================
@app.get("/")
def root():
    return {
        "message": "MIMIC CNN+Transformer API is running",
        "docs": "/docs",
        "health": "/health",
        "flows": [
            "/mimic/predict",
            "/mimic/stream/update",
            "/mimic/stream/state/{patient_id}",
            "/mimic/stream/reset/{patient_id}",
        ],
        "mode": "raw_values_mask_delta_normalized_inside_api",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": DEVICE,
        "model_name": model_name,
        "model_path": str(MODEL_PATH),
        "raw_meta_path": str(RAW_META_PATH),
        "norm_params_path": str(NORM_PARAMS_PATH),
        "feature_dim": feature_dim,
        "seq_len": SEQ_LEN,
        "target_t": TARGET_T,
        "accepts_normalized_input": False,
        "accepts_raw_values_mask_delta_input": True,
        "temperatures": temperature_map,
        "thresholds": thresholds_map,
        "allow_partial_inference": ALLOW_PARTIAL_INFERENCE,
        "buffer_init_mode": BUFFER_INIT_MODE,
    }


# ==========================================================
# FULL 24H FLOW
# ==========================================================
@app.post("/mimic/predict", response_model=MimicPredictResponse)
def mimic_predict(req: MimicPredictRequest):
    if buffer_store is None:
        raise RuntimeError("Buffer store not initialized.")

    raw_x = validate_full_sequence(req.sequence)
    risk = run_model_on_raw_sequence(raw_x, apply_temp=req.apply_temperature)

    if req.persist_to_stream_state and req.patient_id:
        buffer_store.set_full_buffer(req.patient_id, raw_x, last_risk=risk)

    decisions: Dict[str, DecisionBand] = {}
    triggered: List[str] = []

    for hz in HORIZONS:
        decisions[hz] = choose_level(risk[hz], hz)
        if decisions[hz].level in {"MEDIUM", "HIGH"}:
            triggered.append(hz)

    recommended_action = summarize_action(decisions)

    return MimicPredictResponse(
        patient_id=req.patient_id,
        risk=risk,
        decision=decisions,
        triggered=triggered,
        recommended_action=recommended_action,
        prediction_stage="full_window",
        model_name=model_name,
        input_shape=[raw_x.shape[0], raw_x.shape[1]],
        context_mode="full_24h",
        temperature_applied=req.apply_temperature,
    )


# ==========================================================
# ROLLING FLOW
# ==========================================================
@app.post("/mimic/stream/update")
def mimic_stream_update(req: MimicStreamUpdateRequest):
    if buffer_store is None:
        raise RuntimeError("Buffer store not initialized.")

    if req.reset_buffer:
        buffer_store.reset(req.patient_id)

    raw_ts = validate_timestep(req.timestep)
    state_before = buffer_store.state(req.patient_id)
    last_risk = state_before["last_risk"]

    updated = buffer_store.update(req.patient_id, raw_ts)

    steps = updated["steps_filled"]
    stage = prediction_stage_from_steps(steps)
    ready_for_full_window = steps >= SEQ_LEN

    stream_complete = (
        req.step_number is not None
        and req.total_steps is not None
        and req.step_number >= req.total_steps
    )

    if not req.run_inference:
        return {
            "patient_id": req.patient_id,
            "steps_filled": steps,
            "ready_for_full_window": ready_for_full_window,
            "prediction_stage": stage,
            "inference_ran": False,
            "context_mode": "rolling",
            "step_number": req.step_number,
            "total_steps": req.total_steps,
            "stream_complete": stream_complete,
            "message": "timestep accepted; inference skipped",
        }

    if not ALLOW_PARTIAL_INFERENCE and not ready_for_full_window:
        return {
            "patient_id": req.patient_id,
            "steps_filled": steps,
            "ready_for_full_window": ready_for_full_window,
            "prediction_stage": stage,
            "inference_ran": False,
            "context_mode": "rolling",
            "step_number": req.step_number,
            "total_steps": req.total_steps,
            "stream_complete": stream_complete,
            "message": "waiting for full 24h window before inference",
        }

    risk = run_model_on_raw_sequence(updated["buffer"], apply_temp=req.apply_temperature)

    decisions: Dict[str, dict] = {}
    triggered: List[str] = []

    for hz in HORIZONS:
        prev_prob = None if last_risk is None else float(last_risk.get(hz))
        band = choose_level(risk[hz], hz, previous_prob=prev_prob)
        decisions[hz] = band.model_dump()
        if band.level in {"MEDIUM", "HIGH"}:
            triggered.append(hz)

    buffer_store.set_last_risk(req.patient_id, risk)
    action = summarize_action({k: DecisionBand(**v) for k, v in decisions.items()})

    response = {
        "patient_id": req.patient_id,
        "steps_filled": steps,
        "ready_for_full_window": ready_for_full_window,
        "prediction_stage": stage,
        "inference_ran": True,
        "risk": risk,
        "decision": decisions,
        "triggered": triggered,
        "recommended_action": action,
        "model_name": model_name,
        "context_mode": "rolling",
        "temperature_applied": req.apply_temperature,
        "step_number": req.step_number,
        "total_steps": req.total_steps,
        "stream_complete": stream_complete,
        "note": (
            "This endpoint expects RAW MIMIC values+mask+delta timesteps in the same feature "
            "layout as X_5min_24h_values.npz. Normalization is applied inside the API."
        ),
    }

    append_stream_log(response)
    return response


@app.get("/mimic/stream/state/{patient_id}", response_model=MimicStreamStateResponse)
def mimic_stream_state(patient_id: str):
    if buffer_store is None:
        raise RuntimeError("Buffer store not initialized.")

    state = buffer_store.state(patient_id)
    steps = state["steps_filled"]
    last_risk = state["last_risk"]
    stage = prediction_stage_from_steps(steps)

    if last_risk is None:
        return MimicStreamStateResponse(
            patient_id=patient_id,
            steps_filled=steps,
            ready_for_full_window=(steps >= SEQ_LEN),
            prediction_stage=stage,
            risk=None,
            decision=None,
            recommended_action=None,
            model_name=model_name,
        )

    decision_levels = {}
    decision_objects = {}

    for hz in HORIZONS:
        band = choose_level(last_risk[hz], hz)
        decision_levels[hz] = band.level
        decision_objects[hz] = band

    action = summarize_action(decision_objects)

    return MimicStreamStateResponse(
        patient_id=patient_id,
        steps_filled=steps,
        ready_for_full_window=(steps >= SEQ_LEN),
        prediction_stage=stage,
        risk=last_risk,
        decision=decision_levels,
        recommended_action=action,
        model_name=model_name,
    )


@app.post("/mimic/stream/reset/{patient_id}")
def mimic_stream_reset(patient_id: str):
    if buffer_store is None:
        raise RuntimeError("Buffer store not initialized.")

    buffer_store.reset(patient_id)
    return {
        "patient_id": patient_id,
        "status": "reset",
        "model_name": model_name,
    }