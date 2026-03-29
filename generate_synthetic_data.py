from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


ActivityLevel = Literal["low", "medium", "high"]


def activity_defaults(activity_level: ActivityLevel) -> dict:
    if activity_level == "low":
        return {
            "movement_mean": -0.8,
            "movement_std": 0.18,
            "acc_dynamic_mean": 0.02,
            "acc_dynamic_std": 0.01,
            "gyro_mean": 0.05,
            "gyro_std": 0.02,
            "activity_id_mode": 0,
        }
    if activity_level == "medium":
        return {
            "movement_mean": 0.0,
            "movement_std": 0.25,
            "acc_dynamic_mean": 0.10,
            "acc_dynamic_std": 0.03,
            "gyro_mean": 0.18,
            "gyro_std": 0.05,
            "activity_id_mode": 2,
        }
    return {
        "movement_mean": 0.9,
        "movement_std": 0.30,
        "acc_dynamic_mean": 0.30,
        "acc_dynamic_std": 0.06,
        "gyro_mean": 0.40,
        "gyro_std": 0.08,
        "activity_id_mode": 4,
    }


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def generate_synthetic_patient_stream(
    subject_id: str = "synthetic001",
    session_type: str = "protocol",
    source_file: str = "synthetic001.csv",
    n_windows: int = 288,
    window_seconds: float = 30.0,
    step_seconds: float = 5.0,
    base_heart_rate: float = 75.0,
    base_activity_level: ActivityLevel = "low",
    seed: int = 42,
    include_event: bool = True,
    event_start: int = 120,
    event_length: int = 30,
    event_hr_increase: float = 28.0,
    event_force_activity_level: ActivityLevel | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic wearable stream data in the same format as the PAMAP2-derived CSV.

    Columns:
      subject_id, session_type, source_file, window_index, t_start, t_end,
      hr_last, hr_mean, hr_std, hr_trend, acc_mag_mean, gyro_mag_mean,
      activity_id_mode, n_samples, acc_dynamic, acc_dynamic_z, gyro_mag_z,
      movement_score, activity_level
    """

    random.seed(seed)
    np.random.seed(seed)

    defaults = activity_defaults(base_activity_level)

    rows = []

    # mild circadian-like oscillation
    phase = random.uniform(0, 2 * math.pi)

    for i in range(n_windows):
        t_start = i * step_seconds
        t_end = t_start + window_seconds

        # baseline variation
        circadian = 3.0 * math.sin((i / max(n_windows, 1)) * 2 * math.pi + phase)
        local_noise = np.random.normal(0, 1.5)

        current_activity = base_activity_level
        event_active = False

        if include_event and event_start <= i < event_start + event_length:
            event_active = True
            if event_force_activity_level is not None:
                current_activity = event_force_activity_level

        act = activity_defaults(current_activity)

        hr_mean = base_heart_rate + circadian + local_noise

        # activity effect on HR
        if current_activity == "medium":
            hr_mean += np.random.normal(6.0, 2.0)
        elif current_activity == "high":
            hr_mean += np.random.normal(14.0, 3.0)

        # optional abnormal event
        if event_active:
            hr_mean += event_hr_increase + np.random.normal(0.0, 2.0)

        hr_std = abs(np.random.normal(2.5, 1.2))
        if current_activity == "medium":
            hr_std += np.random.normal(1.0, 0.4)
        elif current_activity == "high":
            hr_std += np.random.normal(2.0, 0.6)
        if event_active:
            hr_std += np.random.normal(2.5, 0.8)

        hr_std = clamp(hr_std, 0.3, 15.0)

        hr_trend = np.random.normal(0.0, 2.0)
        if current_activity == "medium":
            hr_trend += np.random.normal(1.5, 1.0)
        elif current_activity == "high":
            hr_trend += np.random.normal(3.0, 1.5)
        if event_active:
            hr_trend += np.random.normal(8.0, 2.5)

        hr_trend = clamp(hr_trend, -20.0, 20.0)

        hr_last = hr_mean + np.random.normal(0.0, max(0.8, hr_std / 2.5))
        hr_last = clamp(hr_last, 35.0, 180.0)
        hr_mean = clamp(hr_mean, 35.0, 180.0)

        acc_dynamic = abs(np.random.normal(act["acc_dynamic_mean"], act["acc_dynamic_std"]))
        gyro_mag_mean = abs(np.random.normal(act["gyro_mean"], act["gyro_std"]))
        movement_score = np.random.normal(act["movement_mean"], act["movement_std"])

        # acc_mag_mean is not essential for your current flow, but keep it for format compatibility
        acc_mag_mean = 9.81 + acc_dynamic

        activity_id_mode = act["activity_id_mode"]
        n_samples = int(window_seconds * 100)  # mimic 100 Hz source windows

        rows.append(
            {
                "subject_id": subject_id,
                "session_type": session_type,
                "source_file": source_file,
                "window_index": i,
                "t_start": round(t_start, 2),
                "t_end": round(t_end, 2),
                "hr_last": round(hr_last, 6),
                "hr_mean": round(hr_mean, 6),
                "hr_std": round(hr_std, 6),
                "hr_trend": round(hr_trend, 6),
                "acc_mag_mean": round(acc_mag_mean, 6),
                "gyro_mag_mean": round(gyro_mag_mean, 6),
                "activity_id_mode": activity_id_mode,
                "n_samples": n_samples,
                "acc_dynamic": round(acc_dynamic, 6),
                # placeholders for now; computed properly below across the whole dataset
                "acc_dynamic_z": 0.0,
                "gyro_mag_z": 0.0,
                "movement_score": round(movement_score, 6),
                "activity_level": current_activity,
            }
        )

    df = pd.DataFrame(rows)

    # recompute z-scores consistently across the generated patient dataset
    acc_mu = df["acc_dynamic"].mean()
    acc_sd = df["acc_dynamic"].std(ddof=0)
    gyro_mu = df["gyro_mag_mean"].mean()
    gyro_sd = df["gyro_mag_mean"].std(ddof=0)

    if acc_sd < 1e-8:
        df["acc_dynamic_z"] = 0.0
    else:
        df["acc_dynamic_z"] = (df["acc_dynamic"] - acc_mu) / acc_sd

    if gyro_sd < 1e-8:
        df["gyro_mag_z"] = 0.0
    else:
        df["gyro_mag_z"] = (df["gyro_mag_mean"] - gyro_mu) / gyro_sd

    # keep movement_score as the main synthetic movement signal, but optionally
    # make it slightly more consistent with the z-scored components
    df["movement_score"] = (
        0.5 * df["acc_dynamic_z"].clip(-3, 3) +
        0.5 * df["gyro_mag_z"].clip(-3, 3)
    ).round(6)

    return df


if __name__ == "__main__":
    OUTPUT_PATH = Path("synthetic_patient_stream.csv")

    df = generate_synthetic_patient_stream(
        subject_id="synthetic108",
        session_type="protocol",
        source_file="synthetic108.csv",
        n_windows=400,
        base_heart_rate=200, #update for base HR
        base_activity_level="low", #update for base activity
        seed=123,
        include_event=True,
        event_start=140,
        event_length=35,
        event_hr_increase=30.0,
        event_force_activity_level="low",  # suspicious low-activity HR rise
    )

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved: {OUTPUT_PATH.resolve()}")
    print(df.head(10).to_string(index=False))