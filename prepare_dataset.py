
import pandas as pd
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

INPUT_FILE = Path("dataset/raw/rba-dataset.csv")

OUTPUT_DIR = Path("dataset/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "rba_selected_users.csv"

CHUNK_SIZE = 100000

# ==========================================
# 2. FIRST PASS
# IDENTIFY ACCOUNT TAKEOVER USERS
# ==========================================

print("=" * 60)
print("PASS 1: IDENTIFYING ACCOUNT TAKEOVER USERS")
print("=" * 60)

takeover_users = set()

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    positive_users = chunk.loc[
        chunk["Is Account Takeover"] == True,
        "User ID"
    ]

    takeover_users.update(positive_users.dropna().tolist())

    if chunk_number % 20 == 0:
        print(
            f"Scanned {chunk_number * CHUNK_SIZE:,} records"
        )

print("\nUnique takeover-associated users:", len(takeover_users))

# ==========================================
# 3. SECOND PASS
# SELECT COMPLETE USER HISTORIES
# ==========================================

print("\n" + "=" * 60)
print("PASS 2: EXTRACTING SELECTED USER HISTORIES")
print("=" * 60)

if OUTPUT_FILE.exists():
    OUTPUT_FILE.unlink()

total_selected = 0
selected_takeovers = 0
first_chunk = True

for chunk_number, chunk in enumerate(
    pd.read_csv(
        INPUT_FILE,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ),
    start=1
):

    # Select approximately 0.5% of users
    normal_sample = (
        chunk["User ID"].mod(1000) < 5
    )

    # Always retain users associated with takeover labels
    takeover_sample = chunk["User ID"].isin(
        takeover_users
    )

    # Combine both groups
    selected = chunk[
        normal_sample | takeover_sample
    ]

    if not selected.empty:

        selected.to_csv(
            OUTPUT_FILE,
            mode="w" if first_chunk else "a",
            header=first_chunk,
            index=False
        )

        first_chunk = False

        total_selected += len(selected)

        selected_takeovers += int(
            selected["Is Account Takeover"].sum()
        )

    if chunk_number % 20 == 0:
        print(
            f"Processed {chunk_number * CHUNK_SIZE:,} records"
        )

# ==========================================
# 4. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATASET SAMPLING COMPLETED")
print("=" * 60)

print("Original dataset records: 31,269,264")
print("Selected records:", f"{total_selected:,}")
print("Selected takeover records:", selected_takeovers)

print("\nOutput file:")
print(OUTPUT_FILE)

print("\nDataset successfully prepared!")
