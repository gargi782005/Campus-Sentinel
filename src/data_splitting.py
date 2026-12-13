
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ---------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "dataset" / "processed" / "rba_features.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
RESULTS_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# 2. LOAD FEATURE DATASET
# ---------------------------------------

df = pd.read_csv(INPUT_PATH)

df["Is Account Takeover"] = (
    df["Is Account Takeover"].astype(bool)
)

print("Original Dataset Shape:", df.shape)

# ---------------------------------------
# 3. CREATE USER-LEVEL TARGET
# ---------------------------------------

# A user is positive if they have at least
# one account takeover record.

user_labels = (
    df.groupby("User ID")["Is Account Takeover"]
    .max()
    .astype(int)
)

user_ids = user_labels.index.to_numpy()
user_targets = user_labels.to_numpy()

print("\nTotal Unique Users:", len(user_ids))
print("\nUser-Level Target Distribution:")
print(user_labels.value_counts())

# ---------------------------------------
# 4. SPLIT USERS: 70% TRAIN, 30% TEMP
# ---------------------------------------

train_users, temp_users = train_test_split(
    user_ids,
    test_size=0.30,
    random_state=42,
    stratify=user_targets
)

# ---------------------------------------
# 5. SPLIT TEMP: 15% VALIDATION, 15% TEST
# ---------------------------------------

temp_labels = user_labels.loc[temp_users].to_numpy()

val_users, test_users = train_test_split(
    temp_users,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

# ---------------------------------------
# 6. CREATE DATASETS
# ---------------------------------------

train_df = df[df["User ID"].isin(train_users)].copy()

val_df = df[df["User ID"].isin(val_users)].copy()

test_df = df[df["User ID"].isin(test_users)].copy()

# ---------------------------------------
# 7. VERIFY USER SEPARATION
# ---------------------------------------

train_set = set(train_users)
val_set = set(val_users)
test_set = set(test_users)

assert train_set.isdisjoint(val_set)
assert train_set.isdisjoint(test_set)
assert val_set.isdisjoint(test_set)

# ---------------------------------------
# 8. SAVE DATASETS
# ---------------------------------------

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "test.csv",
    index=False
)

# ---------------------------------------
# 9. DISPLAY SPLIT INFORMATION
# ---------------------------------------

datasets = {
    "Training": train_df,
    "Validation": val_df,
    "Testing": test_df
}

summary = []

print("\n========== DATA SPLIT SUMMARY ==========")

for name, data in datasets.items():

    total = len(data)
    positive = int(data["Is Account Takeover"].sum())
    negative = total - positive

    unique_users = data["User ID"].nunique()

    print(f"\n{name} Dataset")
    print("Records:", total)
    print("Unique Users:", unique_users)
    print("Normal Records:", negative)
    print("Takeover Records:", positive)

    summary.append({
        "Dataset": name,
        "Records": total,
        "Unique Users": unique_users,
        "Normal Records": negative,
        "Takeover Records": positive
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS_DIR / "data_split_summary.csv",
    index=False
)

print("\nUser overlap check: PASSED")
print("All datasets saved successfully!")
