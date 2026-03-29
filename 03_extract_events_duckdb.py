import os
import json
import duckdb

# ----------------------------
# Robust base paths
# ----------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MIMIC_ROOT = os.path.join(BASE_DIR, "data", "raw", "mimic4", "mimic-iv-3.1")

COHORT_PATH = os.path.join(BASE_DIR, "data", "interim", "mimic_cohort_stays.parquet")
VITALS_JSON = os.path.join(BASE_DIR, "data", "processed", "itemids_vitals.json")
LABS_JSON = os.path.join(BASE_DIR, "data", "processed", "itemids_labs.json")

CHARTEVENTS = os.path.join(MIMIC_ROOT, "icu", "chartevents.csv.gz")
LABEVENTS = os.path.join(MIMIC_ROOT, "hosp", "labevents.csv.gz")

OUT_DIR = os.path.join(BASE_DIR, "data", "interim")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_VITALS = os.path.join(OUT_DIR, "chartevents_vitals_24h.parquet")
OUT_LABS = os.path.join(OUT_DIR, "labevents_labs_24h.parquet")

# ----------------------------
# Load itemids from JSON
# ----------------------------
def flatten_itemids(d: dict) -> list[int]:
    ids = []
    for _, v in d.items():
        ids.extend(v)
    # unique + stable order
    return sorted(set(int(x) for x in ids))

with open(VITALS_JSON, "r", encoding="utf-8") as f:
    vitals_map = json.load(f)
with open(LABS_JSON, "r", encoding="utf-8") as f:
    labs_map = json.load(f)

vital_itemids = flatten_itemids(vitals_map)
lab_itemids = flatten_itemids(labs_map)

print("Vital itemids:", vital_itemids)
print("Lab itemids:", lab_itemids)

# ----------------------------
# DuckDB extraction
# ----------------------------
con = duckdb.connect(database=":memory:")

# Load cohort parquet (fast)
con.execute(f"CREATE VIEW cohort AS SELECT * FROM read_parquet('{COHORT_PATH}');")

# Create small itemid tables in DuckDB
con.execute("CREATE TEMP TABLE vital_itemids(itemid INTEGER);")
con.executemany("INSERT INTO vital_itemids VALUES (?);", [(x,) for x in vital_itemids])

con.execute("CREATE TEMP TABLE lab_itemids(itemid INTEGER);")
con.executemany("INSERT INTO lab_itemids VALUES (?);", [(x,) for x in lab_itemids])

# Views over huge CSVs (lazy scan)
con.execute(f"CREATE VIEW chartevents AS SELECT * FROM read_csv_auto('{CHARTEVENTS}');")
con.execute(f"CREATE VIEW labevents AS SELECT * FROM read_csv_auto('{LABEVENTS}');")

# ----------------------------
# 5.1 Extract vitals from chartevents (stay_id join + 24h window)
# ----------------------------
q_vitals = f"""
COPY (
  SELECT
    ce.stay_id,
    ce.charttime::TIMESTAMP AS charttime,
    ce.itemid,
    ce.valuenum
  FROM chartevents ce
  INNER JOIN cohort c
    ON ce.stay_id = c.stay_id
  INNER JOIN vital_itemids vi
    ON ce.itemid = vi.itemid
  WHERE ce.valuenum IS NOT NULL
    AND ce.charttime IS NOT NULL
    AND ce.charttime::TIMESTAMP >= c.intime
    AND ce.charttime::TIMESTAMP <  c.intime + INTERVAL '24 hours'
)
TO '{OUT_VITALS}'
(FORMAT PARQUET, COMPRESSION ZSTD);
"""
con.execute(q_vitals)
print("✅ Saved vitals parquet:", OUT_VITALS)

# ----------------------------
# 5.2 Extract labs from labevents (hadm_id join + 24h from ICU intime)
# ----------------------------
q_labs = f"""
COPY (
  SELECT
    le.hadm_id,
    c.stay_id,
    le.charttime::TIMESTAMP AS charttime,
    le.itemid,
    le.valuenum
  FROM labevents le
  INNER JOIN cohort c
    ON le.hadm_id = c.hadm_id
  INNER JOIN lab_itemids li
    ON le.itemid = li.itemid
  WHERE le.valuenum IS NOT NULL
    AND le.charttime IS NOT NULL
    AND le.charttime::TIMESTAMP >= c.intime
    AND le.charttime::TIMESTAMP <  c.intime + INTERVAL '24 hours'
)
TO '{OUT_LABS}'
(FORMAT PARQUET, COMPRESSION ZSTD);
"""
con.execute(q_labs)
print("✅ Saved labs parquet:", OUT_LABS)

# ----------------------------
# 5.3 Sanity checks
# ----------------------------
v_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{OUT_VITALS}')").fetchone()[0]
l_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{OUT_LABS}')").fetchone()[0]
v_stays = con.execute(f"SELECT COUNT(DISTINCT stay_id) FROM read_parquet('{OUT_VITALS}')").fetchone()[0]
l_stays = con.execute(f"SELECT COUNT(DISTINCT stay_id) FROM read_parquet('{OUT_LABS}')").fetchone()[0]

print("\n--- Sanity ---")
print("Vitals rows:", v_cnt, "| distinct stays:", v_stays)
print("Labs rows:", l_cnt, "| distinct stays:", l_stays)