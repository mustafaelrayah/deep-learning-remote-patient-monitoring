import os
import duckdb
import pandas as pd

# ----------------------------
# CONFIG
# ----------------------------
MIMIC_ROOT = r"..\..\data\raw\mimic4\mimic-iv-3.1"
OUT_PATH = r"..\..\data\interim\mimic_cohort_stays.parquet"

ICU_ICUSTAYS = os.path.join(MIMIC_ROOT, "icu", "icustays.csv.gz")
HOSP_ADMISSIONS = os.path.join(MIMIC_ROOT, "hosp", "admissions.csv.gz")
HOSP_PATIENTS = os.path.join(MIMIC_ROOT, "hosp", "patients.csv.gz")
HOSP_DIAG = os.path.join(MIMIC_ROOT, "hosp", "diagnoses_icd.csv.gz")

# ICD-10 prefixes for CVD cohort (expand later if needed)
CVD_PREFIXES = ["I50", "I21", "I48", "I25", "I42"]

#I50	Heart failure
#I21	Acute MI
#I48	Atrial fibrillation
#I25	Chronic ischemic heart disease
#I42	Cardiomyopathy

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# ----------------------------
# DUCKDB
# ----------------------------
con = duckdb.connect(database=":memory:") #create DB in memory

# Load CSVs as views (no full import needed)
con.execute(f"CREATE VIEW icustays AS SELECT * FROM read_csv_auto('{ICU_ICUSTAYS}');")
con.execute(f"CREATE VIEW admissions AS SELECT * FROM read_csv_auto('{HOSP_ADMISSIONS}');")
con.execute(f"CREATE VIEW patients AS SELECT * FROM read_csv_auto('{HOSP_PATIENTS}');")
con.execute(f"CREATE VIEW diagnoses_icd AS SELECT * FROM read_csv_auto('{HOSP_DIAG}');")

# Build prefix filter for ICD codes
#prefix_pred = " OR ".join([f"startswith(upper(trim(icd_code)), '{p}')" for p in CVD_PREFIXES])
prefix_pred = " OR ".join([f"starts_with(upper(trim(icd_code)), '{p}')" for p in CVD_PREFIXES])

query = f"""
WITH
adult_patients AS (
  SELECT subject_id, gender, anchor_age, anchor_year, dod
  FROM patients
  WHERE anchor_age >= 18
),
icu_24h AS (
  SELECT subject_id, hadm_id, stay_id, intime, outtime, los
  FROM icustays
  WHERE los >= 1.0
),
stays_adult AS (
  SELECT s.*, p.gender, p.anchor_age, p.anchor_year, p.dod
  FROM icu_24h s
  INNER JOIN adult_patients p USING(subject_id)
),
first_stay_per_hadm AS (
  SELECT *
  FROM (
    SELECT
      *,
      row_number() OVER (PARTITION BY hadm_id ORDER BY intime) AS rn
    FROM stays_adult
  )
  WHERE rn = 1
),
admit_ctx AS (
  SELECT hadm_id, admittime, dischtime, deathtime, hospital_expire_flag
  FROM admissions
),
cvd_hadm AS (
  SELECT DISTINCT hadm_id, 1 AS cvd_flag
  FROM diagnoses_icd
  WHERE icd_version = 10
    AND ({prefix_pred})
)
SELECT
  f.subject_id,
  f.hadm_id,
  f.stay_id,
  f.intime::TIMESTAMP AS intime,
  f.outtime::TIMESTAMP AS outtime,
  f.los,
  f.gender,
  f.anchor_age,
  a.admittime::TIMESTAMP AS admittime,
  a.dischtime::TIMESTAMP AS dischtime,
  a.deathtime::TIMESTAMP AS deathtime,
  a.hospital_expire_flag,
  COALESCE(c.cvd_flag, 0) AS cvd_flag
FROM first_stay_per_hadm f
LEFT JOIN admit_ctx a USING(hadm_id)
LEFT JOIN cvd_hadm c USING(hadm_id)
WHERE f.outtime IS NOT NULL AND f.intime IS NOT NULL AND f.outtime >= f.intime
"""

df = con.execute(query).df()

df.to_parquet(OUT_PATH, index=False)

print("✅ Cohort saved:", OUT_PATH)
print("Rows:", len(df))
print("CVD rows:", int(df["cvd_flag"].sum()))
if "hospital_expire_flag" in df.columns:
    print("Mortality rate (hospital_expire_flag):", float(df["hospital_expire_flag"].mean()))