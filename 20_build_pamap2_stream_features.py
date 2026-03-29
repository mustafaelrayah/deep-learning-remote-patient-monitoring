from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


RAW_ROOT = Path("../../data/raw/pamap2")
PROTOCOL_DIR = RAW_ROOT / "Protocol"
OPTIONAL_DIR = RAW_ROOT / "Optional"

OUT_CSV = Path("../../data/processed/pamap2_stream_features.csv")
OUT_META = Path("../../data/processed/pamap2_stream_features_meta.json")

USE_OPTIONAL = True
MIN_ROWS_PER_FILE = 10

# rolling window config
WINDOW_SECONDS = 30.0
STEP_SECONDS = 5.0

# physics / feature config
GRAVITY = 9.81

# PAMAP2 columns
COL_TIMESTAMP = 0
COL_ACTIVITY = 1
COL_HR = 2

# chest IMU indices
COL_CHEST_ACC_X = 21
COL_CHEST_ACC_Y = 22
COL_CHEST_ACC_Z = 23

COL_CHEST_GYRO_X = 27
COL_CHEST_GYRO_Y = 28
COL_CHEST_GYRO_Z = 29


def list_dat_files() -> List[Tuple[Path, str]]:
    files: List[Tuple[Path, str]] = []

    if PROTOCOL_DIR.exists():
        for p in sorted(PROTOCOL_DIR.glob("*.dat")):
            files.append((p, "protocol"))

    if USE_OPTIONAL and OPTIONAL_DIR.exists():
        for p in sorted(OPTIONAL_DIR.glob("*.dat")):
            files.append((p, "optional"))

    if not files:
        raise FileNotFoundError(f"No .dat files found under {RAW_ROOT}")

    return files


def safe_zscore(series: pd.Series) -> pd.Series:
    x = pd.to_numeric(series, errors="coerce").astype(float)
    mu = x.mean()
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd < 1e-8:
        return pd.Series(np.zeros(len(x)), index=x.index, dtype=float)
    return (x - mu) / sd


def load_subject_session(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        engine="python",
        na_values=["NaN", "nan"],
    )

    if len(df) < MIN_ROWS_PER_FILE:
        raise RuntimeError(f"{path.name}: too few rows")

    needed_cols = [
        COL_TIMESTAMP, COL_ACTIVITY, COL_HR,
        COL_CHEST_ACC_X, COL_CHEST_ACC_Y, COL_CHEST_ACC_Z,
        COL_CHEST_GYRO_X, COL_CHEST_GYRO_Y, COL_CHEST_GYRO_Z,
    ]

    if df.shape[1] <= max(needed_cols):
        raise RuntimeError(f"{path.name}: not enough columns")

    out = pd.DataFrame({
        "timestamp": pd.to_numeric(df.iloc[:, COL_TIMESTAMP], errors="coerce"),
        "activity_id": pd.to_numeric(df.iloc[:, COL_ACTIVITY], errors="coerce"),
        "heart_rate": pd.to_numeric(df.iloc[:, COL_HR], errors="coerce"),
        "chest_acc_x": pd.to_numeric(df.iloc[:, COL_CHEST_ACC_X], errors="coerce"),
        "chest_acc_y": pd.to_numeric(df.iloc[:, COL_CHEST_ACC_Y], errors="coerce"),
        "chest_acc_z": pd.to_numeric(df.iloc[:, COL_CHEST_ACC_Z], errors="coerce"),
        "chest_gyro_x": pd.to_numeric(df.iloc[:, COL_CHEST_GYRO_X], errors="coerce"),
        "chest_gyro_y": pd.to_numeric(df.iloc[:, COL_CHEST_GYRO_Y], errors="coerce"),
        "chest_gyro_z": pd.to_numeric(df.iloc[:, COL_CHEST_GYRO_Z], errors="coerce"),
    })

    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    if len(out) < MIN_ROWS_PER_FILE:
        raise RuntimeError(f"{path.name}: too few usable rows")

    out["acc_mag"] = np.sqrt(
        out["chest_acc_x"] ** 2 +
        out["chest_acc_y"] ** 2 +
        out["chest_acc_z"] ** 2
    )

    out["gyro_mag"] = np.sqrt(
        out["chest_gyro_x"] ** 2 +
        out["chest_gyro_y"] ** 2 +
        out["chest_gyro_z"] ** 2
    )

    return out[["timestamp", "activity_id", "heart_rate", "acc_mag", "gyro_mag"]]


def safe_mode(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) == 0:
        return np.nan
    m = s.mode()
    return float(m.iloc[0]) if len(m) else float(s.iloc[-1])


def build_rolling_windows(
    df: pd.DataFrame,
    subject_id: str,
    session_type: str,
    source_file: str,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    t_min = float(df["timestamp"].min())
    t_max = float(df["timestamp"].max())

    rows = []
    win_idx = 0
    start = t_min

    while start + WINDOW_SECONDS <= t_max:
        end = start + WINDOW_SECONDS
        chunk = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]

        if len(chunk) > 0:
            hr = chunk["heart_rate"].dropna()
            acc = chunk["acc_mag"].dropna()
            gyro = chunk["gyro_mag"].dropna()
            act = chunk["activity_id"].dropna()

            hr_last = float(hr.iloc[-1]) if len(hr) else np.nan
            hr_mean = float(hr.mean()) if len(hr) else np.nan
            hr_std = float(hr.std(ddof=0)) if len(hr) > 1 else (0.0 if len(hr) == 1 else np.nan)

            if len(hr) >= 2:
                hr_trend = float(hr.iloc[-1] - hr.iloc[0])
            else:
                hr_trend = np.nan

            acc_mean = float(acc.mean()) if len(acc) else np.nan
            gyro_mean = float(gyro.mean()) if len(gyro) else np.nan
            act_mode = safe_mode(act)

            rows.append({
                "subject_id": subject_id,
                "session_type": session_type,
                "source_file": source_file,
                "window_index": win_idx,
                "t_start": float(start),
                "t_end": float(end),
                "hr_last": hr_last,
                "hr_mean": hr_mean,
                "hr_std": hr_std,
                "hr_trend": hr_trend,
                "acc_mag_mean": acc_mean,
                "gyro_mag_mean": gyro_mean,
                "activity_id_mode": act_mode,
                "n_samples": int(len(chunk)),
            })

        start += STEP_SECONDS
        win_idx += 1

    return pd.DataFrame(rows)


def main():
    files = list_dat_files()
    print(f"Found {len(files)} PAMAP2 session files")

    all_rows = []
    sessions_meta = []

    for path, session_type in files:
        subject_id = path.stem
        print(f"Loading {session_type}: {path.name}")

        try:
            df = load_subject_session(path)
            windows = build_rolling_windows(
                df=df,
                subject_id=subject_id,
                session_type=session_type,
                source_file=path.name,
            )
        except Exception as e:
            print(f"[WARN] Skipping {path.name}: {e}")
            continue

        if windows.empty:
            print(f"[WARN] No windows produced for {path.name}")
            continue

        all_rows.append(windows)

        sessions_meta.append({
            "subject_id": subject_id,
            "session_type": session_type,
            "source_file": path.name,
            "n_windows": int(len(windows)),
            "t_start": float(windows["t_start"].min()),
            "t_end": float(windows["t_end"].max()),
        })

    if not all_rows:
        raise RuntimeError("No PAMAP2 rolling-window features were produced")

    out_df = pd.concat(all_rows, ignore_index=True)

    # ------------------------------------------------------
    # derive movement/context features on the full dataset
    # ------------------------------------------------------
    out_df["acc_dynamic"] = (out_df["acc_mag_mean"] - GRAVITY).abs()

    out_df["acc_dynamic_z"] = safe_zscore(out_df["acc_dynamic"])
    out_df["gyro_mag_z"] = safe_zscore(out_df["gyro_mag_mean"])

    out_df["movement_score"] = (
        0.5 * out_df["acc_dynamic_z"].clip(lower=-3, upper=3) +
        0.5 * out_df["gyro_mag_z"].clip(lower=-3, upper=3)
    )

    p33 = out_df["movement_score"].quantile(0.33)
    p66 = out_df["movement_score"].quantile(0.66)

    def to_activity_level(x: float) -> str:
        if not np.isfinite(x):
            return "unknown"
        if x <= p33:
            return "low"
        elif x <= p66:
            return "medium"
        return "high"

    out_df["activity_level"] = out_df["movement_score"].apply(to_activity_level)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_CSV, index=False)

    meta = {
        "description": "PAMAP2 chest-only rolling-window wearable stream features",
        "source_root": str(RAW_ROOT),
        "used_optional_sessions": USE_OPTIONAL,
        "window_seconds": WINDOW_SECONDS,
        "step_seconds": STEP_SECONDS,
        "gravity_reference": GRAVITY,
        "feature_columns": [
            "hr_last",
            "hr_mean",
            "hr_std",
            "hr_trend",
            "acc_mag_mean",
            "acc_dynamic",
            "gyro_mag_mean",
            "movement_score",
            "activity_level",
            "activity_id_mode",
        ],
        "n_rows": int(len(out_df)),
        "n_sessions": int(len(sessions_meta)),
        "sessions": sessions_meta,
        "notes": [
            "Rolling windows are intended to simulate a wearable stream for agentic reasoning.",
            "acc_mag_mean includes gravity; acc_dynamic removes the static gravity component approximately.",
            "movement_score is a simple combined normalized movement proxy.",
            "activity_level is percentile-based (low/medium/high) and not a clinical ground truth label.",
        ],
    }

    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Saved: {OUT_CSV}")
    print(f"✅ Saved: {OUT_META}")
    print("Shape:", out_df.shape)
    print(out_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()