import os, json
import numpy as np
import pandas as pd
import duckdb

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERIM = os.path.join(BASE_DIR, "data", "interim")
PROCESSED = os.path.join(BASE_DIR, "data", "processed")

COHORT = os.path.join(INTERIM, "mimic_cohort_stays.parquet")
X_NPZ = os.path.join(PROCESSED, "X_5min_24h_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")

OUT_SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20

# Load stay order used by X/Y
stay_ids = np.load(X_NPZ, allow_pickle=True)["stay_id"].astype(np.int64)
y_stays = np.load(Y_NPZ, allow_pickle=True)["stay_id"].astype(np.int64)
assert np.array_equal(stay_ids, y_stays), "X/Y stay_id order mismatch!"

# Load cohort -> subject_id mapping
con = duckdb.connect(database=":memory:")
con.execute(f"CREATE VIEW cohort AS SELECT stay_id, subject_id FROM read_parquet('{COHORT}');")
df = con.execute("SELECT stay_id, subject_id FROM cohort").df()

stay_to_subject = dict(zip(df["stay_id"].astype(int), df["subject_id"].astype(int)))

subjects = np.array(sorted(df["subject_id"].unique()), dtype=np.int64)
rng = np.random.default_rng(SEED)
rng.shuffle(subjects)

n = len(subjects)
n_train = int(n * TRAIN_FRAC)
n_val   = int(n * VAL_FRAC)
train_sub = set(subjects[:n_train])
val_sub   = set(subjects[n_train:n_train+n_val])
test_sub  = set(subjects[n_train+n_val:])

# Build stay indices aligned to stay_ids array
train_idx, val_idx, test_idx = [], [], []
missing = 0
for i, sid in enumerate(stay_ids):
    subj = stay_to_subject.get(int(sid))
    if subj is None:
        missing += 1
        continue
    if subj in train_sub: train_idx.append(i)
    elif subj in val_sub: val_idx.append(i)
    else: test_idx.append(i)

split = {
  "seed": SEED,
  "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
  "n_subjects": int(n),
  "n_stays": int(len(stay_ids)),
  "missing_stays_in_map": int(missing),
  "indices": {
      "train": train_idx,
      "val": val_idx,
      "test": test_idx
  }
}

with open(OUT_SPLIT, "w", encoding="utf-8") as f:
    json.dump(split, f)

print("✅ Saved:", OUT_SPLIT)
print("Train/Val/Test stays:", len(train_idx), len(val_idx), len(test_idx))

#06_make_splits
import os, json
import numpy as np
import pandas as pd
import duckdb

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INTERIM = os.path.join(BASE_DIR, "data", "interim")
PROCESSED = os.path.join(BASE_DIR, "data", "processed")

COHORT = os.path.join(INTERIM, "mimic_cohort_stays.parquet")
X_NPZ = os.path.join(PROCESSED, "X_5min_24h_values.npz")
Y_NPZ = os.path.join(PROCESSED, "Y_risk_5min_multiH.npz")

OUT_SPLIT = os.path.join(PROCESSED, "splits_patient_level.json")

SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.10, 0.20

# Load stay order used by X/Y
stay_ids = np.load(X_NPZ, allow_pickle=True)["stay_id"].astype(np.int64)
y_stays = np.load(Y_NPZ, allow_pickle=True)["stay_id"].astype(np.int64)
assert np.array_equal(stay_ids, y_stays), "X/Y stay_id order mismatch!"

# Load cohort -> subject_id mapping
con = duckdb.connect(database=":memory:")
con.execute(f"CREATE VIEW cohort AS SELECT stay_id, subject_id FROM read_parquet('{COHORT}');")
df = con.execute("SELECT stay_id, subject_id FROM cohort").df()

stay_to_subject = dict(zip(df["stay_id"].astype(int), df["subject_id"].astype(int)))

subjects = np.array(sorted(df["subject_id"].unique()), dtype=np.int64)
rng = np.random.default_rng(SEED)
rng.shuffle(subjects)

n = len(subjects)
n_train = int(n * TRAIN_FRAC)
n_val   = int(n * VAL_FRAC)
train_sub = set(subjects[:n_train])
val_sub   = set(subjects[n_train:n_train+n_val])
test_sub  = set(subjects[n_train+n_val:])

# Build stay indices aligned to stay_ids array
train_idx, val_idx, test_idx = [], [], []
missing = 0
for i, sid in enumerate(stay_ids):
    subj = stay_to_subject.get(int(sid))
    if subj is None:
        missing += 1
        continue
    if subj in train_sub: train_idx.append(i)
    elif subj in val_sub: val_idx.append(i)
    else: test_idx.append(i)

split = {
  "seed": SEED,
  "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
  "n_subjects": int(n),
  "n_stays": int(len(stay_ids)),
  "missing_stays_in_map": int(missing),
  "indices": {
      "train": train_idx,
      "val": val_idx,
      "test": test_idx
  }
}

with open(OUT_SPLIT, "w", encoding="utf-8") as f:
    json.dump(split, f)

print("✅ Saved:", OUT_SPLIT)
print("Train/Val/Test stays:", len(train_idx), len(val_idx), len(test_idx))