
import pandas as pd
from pathlib import Path

# Dataset path
file_path = Path("dataset/raw/rba-dataset.csv")

# Process records in batches
chunk_size = 100000

total_rows = 0

login_counts = {}
takeover_counts = {}
attack_ip_counts = {}

missing_counts = None

print("=" * 60)
print("FULL DATASET ANALYSIS")
print("=" * 60)

for chunk_number, chunk in enumerate(
    pd.read_csv(
        file_path,
        chunksize=chunk_size,
        low_memory=False
    ),
    start=1
):

    total_rows += len(chunk)

    # Count successful and failed logins
    counts = chunk["Login Successful"].value_counts(
        dropna=False
    )

    for key, value in counts.items():
        login_counts[key] = login_counts.get(key, 0) + value

    # Count account takeover labels
    counts = chunk["Is Account Takeover"].value_counts(
        dropna=False
    )

    for key, value in counts.items():
        takeover_counts[key] = (
            takeover_counts.get(key, 0) + value
        )

    # Count attack IP indicators
    counts = chunk["Is Attack IP"].value_counts(
        dropna=False
    )

    for key, value in counts.items():
        attack_ip_counts[key] = (
            attack_ip_counts.get(key, 0) + value
        )

    # Count missing values
    current_missing = chunk.isnull().sum()

    if missing_counts is None:
        missing_counts = current_missing
    else:
        missing_counts += current_missing

    if chunk_number % 20 == 0:
        print(
            f"Processed: {total_rows:,} records"
        )

# ==========================================
# FINAL RESULTS
# ==========================================

print("\n" + "=" * 60)
print("FULL DATASET SUMMARY")
print("=" * 60)

print("\nTotal Records:", f"{total_rows:,}")

print("\nLogin Success Distribution:")
print(login_counts)

print("\nAccount Takeover Distribution:")
print(takeover_counts)

print("\nAttack IP Distribution:")
print(attack_ip_counts)

print("\nMissing Values:")
print(missing_counts)

print("\nFull dataset profiling completed!")
