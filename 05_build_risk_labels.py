import os
import json
import numpy as np
import pandas as pd
import duckdb

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERIM = os.path.join(BASE_DIR, "data", "interim")
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED, exist_ok=True)

COHORT_PATH = os.path.join(INTERIM, "mimic_cohort_stays.parquet")
X_NPZ = os.path.join(PROCESSED, "X_5min_24h_values.npz")  # to reuse stay ordering

OUT_Y = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")
OUT_META = os.path.join(PROCESSED, "Y_risk_5min_multiH_meta.json")

BIN_MIN = 5
T = 288

# horizons in hours (edit if you want)
HORIZONS_H = [6, 12, 24, 48]

# ----------------------------
# Load X stay_id ordering (must match X)
# ----------------------------
x = np.load(X_NPZ, allow_pickle=True)
stay_ids = x["stay_id"].astype(np.int64)
N = len(stay_ids)

# ----------------------------
# Load cohort with DuckDB
# ----------------------------
con = duckdb.connect(database=":memory:")
con.execute(f"""
CREATE VIEW cohort AS
SELECT
  stay_id,
  intime::TIMESTAMP AS intime,
  deathtime::TIMESTAMP AS deathtime,
  hospital_expire_flag
FROM read_parquet('{COHORT_PATH}');
""")

cohort = con.execute("SELECT * FROM cohort").df()
cohort["intime"] = pd.to_datetime(cohort["intime"], errors="coerce")
cohort["deathtime"] = pd.to_datetime(cohort["deathtime"], errors="coerce")

# Map stay_id -> (intime, deathtime)
cmap = cohort.set_index("stay_id")[["intime", "deathtime", "hospital_expire_flag"]].to_dict("index")

# ----------------------------
# Build labels tensor: (N, T, H)
# ----------------------------
H = len(HORIZONS_H)
Y = np.zeros((N, T, H), dtype=np.uint8)

bin_delta = pd.to_timedelta(BIN_MIN, unit="minute")

for i, sid in enumerate(stay_ids):
    rec = cmap.get(int(sid))
    if rec is None:
        continue

    intime = rec["intime"]
    deathtime = rec["deathtime"]

    # If no deathtime, labels stay 0
    if pd.isna(deathtime) or pd.isna(intime):
        continue

    # Only consider deaths after ICU intime
    if deathtime <= intime:
        continue

    # For each timestep t, label if death occurs within [t, t+H]
    for t in range(T):
        t_start = intime + t * bin_delta
        for h_idx, h_hours in enumerate(HORIZONS_H):
            t_end = t_start + pd.to_timedelta(h_hours, unit="hour")
            if (deathtime >= t_start) and (deathtime < t_end):
                Y[i, t, h_idx] = 1

# Save
np.savez_compressed(OUT_Y, Y=Y, stay_id=stay_ids)

meta = {
    "bin_minutes": BIN_MIN,
    "timesteps": T,
    "horizons_hours": HORIZONS_H,
    "shape": [int(N), int(T), int(H)],
    "event": "in-hospital death within horizon window relative to ICU intime",
    "notes": [
        "Labels are time-varying: y[t,h]=1 if deathtime occurs in [t, t+h).",
        "For survivors (no deathtime), labels remain 0.",
        "This supports multi-horizon risk heads and an agentic state loop."
    ]
}
with open(OUT_META, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("✅ Saved:", OUT_Y)
print("✅ Meta :", OUT_META)
print("Y shape:", Y.shape)
print("Positive rates by horizon:", (Y.reshape(-1, H).mean(axis=0)).tolist())