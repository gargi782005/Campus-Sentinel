
import pandas as pd
from pathlib import Path

# ------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR / "dataset" / "processed" / "rba_cleaned.csv"
)

OUTPUT_PATH = (
    BASE_DIR / "dataset" / "processed" / "rba_features.csv"
)

REPORT_PATH = BASE_DIR / "results" / "feature_report.csv"

# ------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------

df = pd.read_csv(INPUT_PATH)

print("Original Dataset Shape:", df.shape)

# ------------------------------------------------
# 3. CONVERT TIMESTAMP
# ------------------------------------------------

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"],
    errors="coerce",
    utc=True
)

df = df.dropna(subset=["Login Timestamp"]).copy()

# ------------------------------------------------
# 4. SORT DATA CHRONOLOGICALLY
# ------------------------------------------------

df = df.sort_values(
    "Login Timestamp",
    kind="stable"
).reset_index(drop=True)

# ------------------------------------------------
# 5. TIME-BASED FEATURES
# ------------------------------------------------

df["Login Hour"] = df["Login Timestamp"].dt.hour

df["Login Day"] = df["Login Timestamp"].dt.day_name()

df["Is Weekend"] = (
    df["Login Timestamp"].dt.dayofweek >= 5
).astype(int)

df["Is Night Login"] = (
    (df["Login Hour"] >= 22) |
    (df["Login Hour"] < 6)
).astype(int)

# ------------------------------------------------
# 6. USER LOGIN HISTORY FEATURES
# ------------------------------------------------

user_group = df.groupby("User ID", sort=False)

# Number of previous login attempts
df["User Previous Attempts"] = user_group.cumcount()

# Current event indicators
df["Failed Current"] = (
    ~df["Login Successful"]
).astype(int)

df["Success Current"] = (
    df["Login Successful"]
).astype(int)

# Cumulative history minus current event
df["User Previous Failed Logins"] = (
    df.groupby("User ID")["Failed Current"].cumsum()
    - df["Failed Current"]
)

df["User Previous Success Logins"] = (
    df.groupby("User ID")["Success Current"].cumsum()
    - df["Success Current"]
)

# Previous failure rate
df["User Previous Failure Rate"] = 0.0

has_history = df["User Previous Attempts"] > 0

df.loc[has_history, "User Previous Failure Rate"] = (
    df.loc[has_history, "User Previous Failed Logins"] /
    df.loc[has_history, "User Previous Attempts"]
)

# ------------------------------------------------
# 7. TIME SINCE PREVIOUS USER LOGIN
# ------------------------------------------------

df["Previous User Login"] = (
    df.groupby("User ID")["Login Timestamp"].shift(1)
)

df["User Time Since Previous Login"] = (
    df["Login Timestamp"] - df["Previous User Login"]
).dt.total_seconds()

# -1 means there is no previous login in the selected data
df["User Time Since Previous Login"] = (
    df["User Time Since Previous Login"].fillna(-1)
)

# ------------------------------------------------
# 8. NEW IP / BROWSER / OS FEATURES
# ------------------------------------------------

df["Previous User IP"] = (
    df.groupby("User ID")["IP Address"].shift(1)
)

df["Previous User Browser"] = (
    df.groupby("User ID")[
        "Browser Name and Version"
    ].shift(1)
)

df["Previous User OS"] = (
    df.groupby("User ID")[
        "OS Name and Version"
    ].shift(1)
)

df["Is New IP Compared to Previous Login"] = (
    df["Previous User IP"].notna() &
    (df["IP Address"] != df["Previous User IP"])
).astype(int)

df["Is New Browser Compared to Previous Login"] = (
    df["Previous User Browser"].notna() &
    (
        df["Browser Name and Version"] !=
        df["Previous User Browser"]
    )
).astype(int)

df["Is New OS Compared to Previous Login"] = (
    df["Previous User OS"].notna() &
    (
        df["OS Name and Version"] !=
        df["Previous User OS"]
    )
).astype(int)

# ------------------------------------------------
# 9. IP LOGIN HISTORY FEATURES
# ------------------------------------------------

ip_group = df.groupby("IP Address", sort=False)

df["IP Previous Attempts"] = ip_group.cumcount()

df["IP Previous Failed Logins"] = (
    df.groupby("IP Address")["Failed Current"].cumsum()
    - df["Failed Current"]
)

# ------------------------------------------------
# 10. REMOVE TEMPORARY COLUMNS
# ------------------------------------------------

df = df.drop(
    columns=[
        "Failed Current",
        "Success Current",
        "Previous User Login",
        "Previous User IP",
        "Previous User Browser",
        "Previous User OS"
    ]
)

# ------------------------------------------------
# 11. SAVE FEATURE DATASET
# ------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

# ------------------------------------------------
# 12. FEATURE REPORT
# ------------------------------------------------

feature_columns = [
    "Login Hour",
    "Login Day",
    "Is Weekend",
    "Is Night Login",
    "User Previous Attempts",
    "User Previous Failed Logins",
    "User Previous Success Logins",
    "User Previous Failure Rate",
    "User Time Since Previous Login",
    "Is New IP Compared to Previous Login",
    "Is New Browser Compared to Previous Login",
    "Is New OS Compared to Previous Login",
    "IP Previous Attempts",
    "IP Previous Failed Logins"
]

report = pd.DataFrame({
    "Feature Name": feature_columns,
    "Description": [
        "Hour of login",
        "Day of login",
        "Whether login occurred on weekend",
        "Whether login occurred at night",
        "Previous login attempts by user",
        "Previous failed logins by user",
        "Previous successful logins by user",
        "Historical user failure rate",
        "Seconds since previous user login",
        "IP differs from previous user login",
        "Browser differs from previous user login",
        "Operating system differs from previous user login",
        "Previous attempts from this IP",
        "Previous failed attempts from this IP"
    ]
})

report.to_csv(REPORT_PATH, index=False)

# ------------------------------------------------
# 13. DISPLAY RESULTS
# ------------------------------------------------

print("\nFEATURE ENGINEERING COMPLETED!")

print("\nNew Dataset Shape:", df.shape)

print("\nNew Features:")
for feature in feature_columns:
    print(feature)

print("\nAccount Takeover Distribution:")
print(df["Is Account Takeover"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nSaved Feature Dataset:", OUTPUT_PATH)
print("Saved Feature Report:", REPORT_PATH)
