import os
import json
import duckdb
import numpy as np
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERIM = os.path.join(BASE_DIR, "data", "interim")
PROCESSED = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED, exist_ok=True)

COHORT_PATH = os.path.join(INTERIM, "mimic_cohort_stays.parquet")
VITALS_EVENTS = os.path.join(INTERIM, "chartevents_vitals_24h.parquet")
LABS_EVENTS = os.path.join(INTERIM, "labevents_labs_24h.parquet")

VITALS_JSON = os.path.join(BASE_DIR, "data", "processed", "itemids_vitals.json")
LABS_JSON = os.path.join(BASE_DIR, "data", "processed", "itemids_labs.json")

OUT_X = os.path.join(PROCESSED, "X_5min_24h_values.npz")
OUT_META = os.path.join(PROCESSED, "X_5min_24h_meta.json")

BIN_MIN = 5
T = 288
BIN_SECONDS = BIN_MIN * 60

def load_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

vmap = load_json(VITALS_JSON)
lmap = load_json(LABS_JSON)

# Build ordered feature list
VITAL_ORDER = ["heart_rate","sbp","dbp","map","resp_rate","spo2","temperature"]
LAB_ORDER = ["lactate","creatinine","sodium","potassium","hemoglobin","wbc","troponin"]

VITAL_ITEMIDS = {k: vmap[k] for k in VITAL_ORDER}
LAB_ITEMIDS   = {k: lmap[k] for k in LAB_ORDER}

VITAL_AGGS = ["mean","min","max","last"]

# Base channels = vitals*aggs + labs
base_channels = []
for v in VITAL_ORDER:
    for a in VITAL_AGGS:
        base_channels.append(f"{v}_{a}")
for l in LAB_ORDER:
    base_channels.append(l)

F_base = len(base_channels)  # 35
F_total = F_base * 3         # values + mask + delta

print("Base channels:", F_base, "| Total channels per timestep:", F_total)

# DuckDB: load cohort + event tables
con = duckdb.connect(database=":memory:")
con.execute(f"CREATE VIEW cohort AS SELECT stay_id, hadm_id, intime::TIMESTAMP AS intime FROM read_parquet('{COHORT_PATH}');")
con.execute(f"CREATE VIEW vitals AS SELECT stay_id, charttime::TIMESTAMP AS charttime, itemid, valuenum FROM read_parquet('{VITALS_EVENTS}');")
con.execute(f"CREATE VIEW labs AS SELECT stay_id, charttime::TIMESTAMP AS charttime, itemid, valuenum FROM read_parquet('{LABS_EVENTS}');")

# Stay index (stable ordering)
stays = con.execute("SELECT stay_id, hadm_id, intime FROM cohort ORDER BY stay_id").df()
stay_ids = stays["stay_id"].to_numpy()
intime = pd.to_datetime(stays["intime"]).astype("datetime64[s]").to_numpy()

N = len(stay_ids)
print("N stays:", N)

# Preallocate arrays (float32 saves memory)
X_val = np.full((N, T, F_base), np.nan, dtype=np.float32)
X_mask = np.zeros((N, T, F_base), dtype=np.float32)
X_delta = np.full((N, T, F_base), np.nan, dtype=np.float32)

# Map stay_id -> row index
stay_to_idx = {int(s): i for i, s in enumerate(stay_ids)}

# Helper to compute bin index from charttime
def compute_bin_idx(chart_s: np.ndarray, in_s: np.ndarray):
    # both datetime64[s]
    dt = (chart_s - in_s).astype("timedelta64[s]").astype(np.int64)
    b = dt // BIN_SECONDS
    return b

# -----------------------------
# 1) VITALS: aggregate in DuckDB per stay_id, bin, itemid
# -----------------------------
# We'll compute mean/min/max/last by bin.
# last is approximated as arg_max by charttime.
# (DuckDB supports arg_max(value, key))
vital_itemids_flat = sorted({i for ids in VITAL_ITEMIDS.values() for i in ids})

con.execute("CREATE TEMP TABLE vital_ids(itemid INTEGER);")
con.executemany("INSERT INTO vital_ids VALUES (?);", [(int(x),) for x in vital_itemids_flat])

# Create binned vitals table
q_vitals_bin = f"""
WITH v AS (
  SELECT
    v.stay_id,
    v.itemid,
    v.charttime,
    v.valuenum,
    c.intime
  FROM vitals v
  JOIN cohort c ON v.stay_id = c.stay_id
  JOIN vital_ids vi ON v.itemid = vi.itemid
),
b AS (
  SELECT
    stay_id,
    itemid,
    CAST(floor(date_diff('second', intime, charttime) / {BIN_SECONDS}) AS INTEGER) AS bin,
    valuenum,
    charttime
  FROM v
  WHERE charttime >= intime
    AND charttime < intime + INTERVAL '24 hours'
)
SELECT
  stay_id,
  itemid,
  bin,
  avg(valuenum) AS mean_v,
  min(valuenum) AS min_v,
  max(valuenum) AS max_v,
  arg_max(valuenum, charttime) AS last_v,
  count(*) AS n_obs
FROM b
WHERE bin BETWEEN 0 AND {T-1}
GROUP BY stay_id, itemid, bin
"""
vbin = con.execute(q_vitals_bin).df()
print("Binned vitals rows:", len(vbin))

# Fill X for vitals
# Build itemid -> vital_name lookup
itemid_to_vital = {}
for vname, ids in VITAL_ITEMIDS.items():
    for iid in ids:
        itemid_to_vital[int(iid)] = vname

# Channel index lookup
ch_index = {name: j for j, name in enumerate(base_channels)}

for row in vbin.itertuples(index=False):
    i = stay_to_idx.get(int(row.stay_id))
    if i is None:
        continue
    b = int(row.bin)
    vname = itemid_to_vital.get(int(row.itemid))
    if vname is None:
        continue

    # write four agg channels
    for agg_name, value in [("mean", row.mean_v), ("min", row.min_v), ("max", row.max_v), ("last", row.last_v)]:
        cj = ch_index[f"{vname}_{agg_name}"]
        if value is not None:
            X_val[i, b, cj] = float(value)
            X_mask[i, b, cj] = 1.0

# -----------------------------
# 2) LABS: last per bin then forward-fill within stay
# -----------------------------
lab_itemids_flat = sorted({i for ids in LAB_ITEMIDS.values() for i in ids})
con.execute("CREATE TEMP TABLE lab_ids(itemid INTEGER);")
con.executemany("INSERT INTO lab_ids VALUES (?);", [(int(x),) for x in lab_itemids_flat])

q_labs_bin = f"""
WITH l AS (
  SELECT
    l.stay_id,
    l.itemid,
    l.charttime,
    l.valuenum,
    c.intime
  FROM labs l
  JOIN cohort c ON l.stay_id = c.stay_id
  JOIN lab_ids li ON l.itemid = li.itemid
),
b AS (
  SELECT
    stay_id,
    itemid,
    CAST(floor(date_diff('second', intime, charttime) / {BIN_SECONDS}) AS INTEGER) AS bin,
    valuenum,
    charttime
  FROM l
  WHERE charttime >= intime
    AND charttime < intime + INTERVAL '24 hours'
)
SELECT
  stay_id,
  itemid,
  bin,
  arg_max(valuenum, charttime) AS last_v
FROM b
WHERE bin BETWEEN 0 AND {T-1}
GROUP BY stay_id, itemid, bin
"""
lbin = con.execute(q_labs_bin).df()
print("Binned labs rows:", len(lbin))

itemid_to_lab = {}
for lname, ids in LAB_ITEMIDS.items():
    for iid in ids:
        itemid_to_lab[int(iid)] = lname

for row in lbin.itertuples(index=False):
    i = stay_to_idx.get(int(row.stay_id))
    if i is None:
        continue
    b = int(row.bin)
    lname = itemid_to_lab.get(int(row.itemid))
    if lname is None:
        continue
    cj = ch_index[lname]
    if row.last_v is not None:
        X_val[i, b, cj] = float(row.last_v)
        X_mask[i, b, cj] = 1.0

# Forward-fill labs within each stay (values only)
lab_start = len(VITAL_ORDER) * len(VITAL_AGGS)
for i in range(N):
    for j in range(lab_start, F_base):
        col = X_val[i, :, j]
        m = ~np.isnan(col)
        if not m.any():
            continue
        # forward-fill
        last = np.nan
        for t in range(T):
            if not np.isnan(col[t]):
                last = col[t]
            else:
                col[t] = last
        X_val[i, :, j] = col

# -----------------------------
# 3) Compute delta (time since last observation) per channel
# delta in minutes, capped at 24h
# -----------------------------
max_delta = 24 * 60
for i in range(N):
    for j in range(F_base):
        last_seen = None
        for t in range(T):
            if X_mask[i, t, j] == 1.0:
                X_delta[i, t, j] = 0.0
                last_seen = t
            else:
                if last_seen is None:
                    X_delta[i, t, j] = float(max_delta)
                else:
                    X_delta[i, t, j] = float(min(max_delta, (t - last_seen) * BIN_MIN))

# -----------------------------
# Save
# -----------------------------
# Final packing: concatenate along feature dim
X = np.concatenate([X_val, X_mask, X_delta], axis=2).astype(np.float32)
np.savez_compressed(OUT_X, X=X, stay_id=stay_ids)

meta = {
    "bin_minutes": BIN_MIN,
    "timesteps": T,
    "base_channels": base_channels,
    "feature_dim": int(X.shape[2]),
    "layout": {
        "values": [0, F_base-1],
        "mask": [F_base, 2*F_base-1],
        "delta": [2*F_base, 3*F_base-1]
    }
}
with open(OUT_META, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("✅ Saved:", OUT_X)
print("✅ Meta :", OUT_META)
print("Final X shape:", X.shape)