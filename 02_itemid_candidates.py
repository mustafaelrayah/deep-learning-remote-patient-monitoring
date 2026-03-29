import os
import duckdb
import pandas as pd

MIMIC_ROOT = r"..\..\data\raw\mimic4\mimic-iv-3.1"
OUT_DIR = r"..\..\data\interim"
os.makedirs(OUT_DIR, exist_ok=True)

D_ITEMS = os.path.join(MIMIC_ROOT, "icu", "d_items.csv.gz") #d_items = maps itemid → label/unit/category for ICU chart events (vitals, bedside measurements)
D_LABITEMS = os.path.join(MIMIC_ROOT, "hosp", "d_labitems.csv.gz") #d_labitems = maps itemid → label/fluid/category for lab tests

con = duckdb.connect(database=":memory:")

con.execute(f"CREATE VIEW d_items AS SELECT * FROM read_csv_auto('{D_ITEMS}');")
con.execute(f"CREATE VIEW d_labitems AS SELECT * FROM read_csv_auto('{D_LABITEMS}');")

VITAL_QUERIES = {
    "heart_rate": ["heart rate"],
    "sbp": ["arterial bp systolic", "non invasive blood pressure systolic", "systolic blood pressure"],
    "dbp": ["arterial bp diastolic", "non invasive blood pressure diastolic", "diastolic blood pressure"],
    "map": ["arterial bp mean", "non invasive blood pressure mean", "mean blood pressure"],
    "resp_rate": ["respiratory rate"],
    "spo2": ["oxygen saturation", "spo2"],
    "temperature": ["temperature"]
}

LAB_QUERIES = {
    "lactate": ["lactate"],
    "creatinine": ["creatinine"],
    "sodium": ["sodium"],
    "potassium": ["potassium"],
    "hemoglobin": ["hemoglobin"],
    "wbc": ["wbc", "white blood cell"],
    "troponin": ["troponin"]
}

def make_like_pred(keywords):
    # label ILIKE '%kw%'
    return " OR ".join([f"lower(label) LIKE '%{kw.lower()}%'" for kw in keywords])

# Export vitals candidates to Excel (one sheet per vital)
vital_xlsx = os.path.join(OUT_DIR, "itemid_candidates_vitals.xlsx")
with pd.ExcelWriter(vital_xlsx) as w:
    for name, kws in VITAL_QUERIES.items():
        pred = make_like_pred(kws)
        q = f"""
        SELECT itemid, label, category, unitname
        FROM d_items
        WHERE {pred}
        ORDER BY label
        """
        df = con.execute(q).df()
        df.to_excel(w, sheet_name=name[:31], index=False)

# Export labs candidates to Excel
lab_xlsx = os.path.join(OUT_DIR, "itemid_candidates_labs.xlsx")
with pd.ExcelWriter(lab_xlsx) as w:
    for name, kws in LAB_QUERIES.items():
        pred = make_like_pred(kws)
        q = f"""
        SELECT itemid, label, fluid, category
        FROM d_labitems
        WHERE {pred}
        ORDER BY label
        """
        df = con.execute(q).df()
        df.to_excel(w, sheet_name=name[:31], index=False)

print("✅ Candidate itemids saved:")
print(" -", vital_xlsx)
print(" -", lab_xlsx)
print("\nNext: choose itemids from these sheets and we will freeze them into JSON maps.")