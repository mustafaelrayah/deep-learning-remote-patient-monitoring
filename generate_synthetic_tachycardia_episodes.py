from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


ActivityLevel = Literal["low", "medium", "high"]


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def activity_profile(activity_level: ActivityLevel) -> dict:
    if activity_level == "low":
        return {
            "acc_dynamic_mean": 0.015,
            "acc_dynamic_std": 0.008,
            "gyro_mean": 0.045,
            "gyro_std": 0.015,
            "activity_id_mode": 0,
            "movement_base": -0.9,
            "movement_std": 0.12,
        }
    if activity_level == "medium":
        return {
            "acc_dynamic_mean": 0.09,
            "acc_dynamic_std": 0.03,
            "gyro_mean": 0.16,
            "gyro_std": 0.04,
            "activity_id_mode": 2,
            "movement_base": 0.0,
            "movement_std": 0.20,
        }
    return {
        "acc_dynamic_mean": 0.28,
        "acc_dynamic_std": 0.06,
        "gyro_mean": 0.38,
        "gyro_std": 0.07,
        "activity_id_mode": 4,
        "movement_base": 0.9,
        "movement_std": 0.25,
    }


def build_persistent_tachy_episode(
    subject_id: str = "synthetic_tachy_001",
    session_type: str = "protocol",
    source_file: str = "synthetic_tachy_001.csv",
    n_windows: int = 400,
    window_seconds: float = 30.0,
    step_seconds: float = 5.0,
    base_heart_rate: float = 76.0,
    base_activity_level: ActivityLevel = "low",
    seed: int = 42,
    episode_start: int = 120,
    episode_length: int = 60,
    episode_peak_hr: float = 185.0,
    episode_activity_level: ActivityLevel = "low",
    recovery_length: int = 40,
) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)

    rows = []
    phase = random.uniform(0, 2 * math.pi)

    for i in range(n_windows):
        t_start = i * step_seconds
        t_end = t_start + window_seconds

        in_episode = episode_start <= i < episode_start + episode_length
        in_recovery = episode_start + episode_length <= i < episode_start + episode_length + recovery_length

        current_activity = episode_activity_level if in_episode else base_activity_level
        prof = activity_profile(current_activity)

        # base circadian / natural drift
        circadian = 2.5 * math.sin((i / max(n_windows, 1)) * 2 * math.pi + phase)
        baseline_noise = np.random.normal(0, 1.2)

        hr_mean = base_heart_rate + circadian + baseline_noise

        # mild activity effect outside episode
        if not in_episode:
            if current_activity == "medium":
                hr_mean += np.random.normal(7.0, 1.5)
            elif current_activity == "high":
                hr_mean += np.random.normal(15.0, 2.5)

        # persistent abnormal episode
        if in_episode:
            pos = i - episode_start
            ramp_len = max(8, episode_length // 4)
            plateau_start = ramp_len
            plateau_end = max(plateau_start + 1, episode_length - ramp_len)

            if pos < plateau_start:
                frac = pos / plateau_start
                target = base_heart_rate + frac * (episode_peak_hr - base_heart_rate)
                hr_mean = np.random.normal(target, 3.0)
                hr_trend = np.random.normal(10.0, 2.0)
            elif pos < plateau_end:
                hr_mean = np.random.normal(episode_peak_hr, 4.0)
                hr_trend = np.random.normal(1.5, 1.2)
            else:
                frac = (pos - plateau_end) / max(1, episode_length - plateau_end)
                target = episode_peak_hr - frac * 18.0
                hr_mean = np.random.normal(target, 4.0)
                hr_trend = np.random.normal(-4.0, 1.8)

            hr_std = abs(np.random.normal(9.0, 2.0))
        elif in_recovery:
            pos = i - (episode_start + episode_length)
            frac = pos / max(1, recovery_length)
            target = (episode_peak_hr - 15.0) - frac * ((episode_peak_hr - 15.0) - base_heart_rate)
            hr_mean = np.random.normal(target, 3.5)
            hr_trend = np.random.normal(-6.0, 2.0)
            hr_std = abs(np.random.normal(5.5, 1.5))
        else:
            hr_trend = np.random.normal(0.0, 2.0)
            hr_std = abs(np.random.normal(2.2, 0.9))

        hr_mean = clamp(hr_mean, 35.0, 210.0)
        hr_std = clamp(hr_std, 0.3, 18.0)

        hr_last = hr_mean + np.random.normal(0.0, max(1.0, hr_std / 2.2))
        hr_last = clamp(hr_last, 35.0, 210.0)

        acc_dynamic = abs(np.random.normal(prof["acc_dynamic_mean"], prof["acc_dynamic_std"]))
        gyro_mag_mean = abs(np.random.normal(prof["gyro_mean"], prof["gyro_std"]))

        # During suspicious episode, keep movement low on purpose
        if in_episode:
            acc_dynamic = abs(np.random.normal(0.012, 0.005))
            gyro_mag_mean = abs(np.random.normal(0.040, 0.012))
            movement_score = np.random.normal(-1.1, 0.10)
            activity_id_mode = 0
        elif in_recovery:
            movement_score = np.random.normal(-0.5, 0.15)
            activity_id_mode = 0
        else:
            movement_score = np.random.normal(prof["movement_base"], prof["movement_std"])
            activity_id_mode = prof["activity_id_mode"]

        acc_mag_mean = 9.81 + acc_dynamic
        n_samples = int(window_seconds * 100)

        # activity_level is explicitly low during suspicious episode
        if in_episode:
            activity_level = "low"
        elif in_recovery and base_activity_level == "low":
            activity_level = "low"
        else:
            activity_level = current_activity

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
                "acc_dynamic_z": 0.0,
                "gyro_mag_z": 0.0,
                "movement_score": round(movement_score, 6),
                "activity_level": activity_level,
            }
        )

    df = pd.DataFrame(rows)

    # recompute z-scores across this patient stream
    acc_mu = df["acc_dynamic"].mean()
    acc_sd = df["acc_dynamic"].std(ddof=0)
    gyro_mu = df["gyro_mag_mean"].mean()
    gyro_sd = df["gyro_mag_mean"].std(ddof=0)

    df["acc_dynamic_z"] = 0.0 if acc_sd < 1e-8 else ((df["acc_dynamic"] - acc_mu) / acc_sd)
    df["gyro_mag_z"] = 0.0 if gyro_sd < 1e-8 else ((df["gyro_mag_mean"] - gyro_mu) / gyro_sd)

    # keep suspicious episode strongly low movement
    non_episode_idx = ~(
        (df["window_index"] >= episode_start) &
        (df["window_index"] < episode_start + episode_length)
    )
    df.loc[non_episode_idx, "movement_score"] = (
        0.5 * df.loc[non_episode_idx, "acc_dynamic_z"].clip(-3, 3) +
        0.5 * df.loc[non_episode_idx, "gyro_mag_z"].clip(-3, 3)
    )

    df["movement_score"] = df["movement_score"].round(6)
    df["acc_dynamic_z"] = df["acc_dynamic_z"].round(6)
    df["gyro_mag_z"] = df["gyro_mag_z"].round(6)

    return df


if __name__ == "__main__":
    out_path = Path("synthetic_persistent_tachy_low_activity.csv")

    df = build_persistent_tachy_episode(
        subject_id="tachycardia_patient",
        session_type="protocol",
        source_file="tachycardia.csv",
        n_windows=500,
        base_heart_rate=74.0,
        base_activity_level="low",
        seed=123,
        episode_start=150,
        episode_length=80,       # long sustained episode
        episode_peak_hr=190.0,   # very high HR
        episode_activity_level="low",
        recovery_length=50,
    )

    df.to_csv(out_path, index=False)

    print(f"Saved: {out_path.resolve()}")
    print(df.head(10).to_string(index=False))
    print("\nEpisode sample:")
    print(df.iloc[150:160].to_string(index=False))