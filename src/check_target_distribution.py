
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "dataset" / "processed" / "rba_features.csv"
)

df = pd.read_csv(DATA_PATH)

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"],
    errors="coerce",
    utc=True
)

# 1. Overall target distribution
print("\n1. ACCOUNT TAKEOVER DISTRIBUTION")
print(df["Is Account Takeover"].value_counts())

# 2. Positive records by user
positive_records = df[
    df["Is Account Takeover"] == True
]

positive_users = positive_records["User ID"].nunique()

print("\n2. POSITIVE USER INFORMATION")
print("Total takeover records:", len(positive_records))
print("Unique users with takeover records:", positive_users)

# 3. Number of takeover records per user
print("\n3. TAKEOVER RECORDS PER USER")
print(
    positive_records.groupby("User ID")
    .size()
    .describe()
)

# 4. Monthly takeover distribution
print("\n4. MONTHLY TAKEOVER DISTRIBUTION")

positive_records = positive_records.copy()

positive_records["Month"] = (
    positive_records["Login Timestamp"].dt.to_period("M")
)

print(
    positive_records.groupby("Month", observed=True)
    .size()
)

# 5. Date range
print("\n5. DATASET DATE RANGE")
print("Start:", df["Login Timestamp"].min())
print("End:", df["Login Timestamp"].max())

# 6. Positive records by year
print("\n6. YEAR-WISE TAKEOVER DISTRIBUTION")

positive_records["Year"] = (
    positive_records["Login Timestamp"].dt.year
)

print(positive_records["Year"].value_counts().sort_index())

# 7. User overlap check
print("\n7. USER INFORMATION")
print("Total unique users:", df["User ID"].nunique())
print(
    "Users with takeover labels:",
    positive_users
)

print("\nTARGET DISTRIBUTION CHECK COMPLETED!")
