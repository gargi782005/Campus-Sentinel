
import pandas as pd
import ipaddress
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "dataset" / "processed"
    / "rba_selected_users.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "rba_cleaned.csv"
REPORT_FILE = BASE_DIR / "results" / "cleaning_report.csv"

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("=" * 60)
print("CAMPUS WIFI LOGIN ABUSE DETECTION")
print("DATA CLEANING")
print("=" * 60)

df = pd.read_csv(INPUT_FILE, low_memory=False)

original_rows = len(df)

print("\nOriginal Dataset Shape:", df.shape)

# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

print("\n1. REMOVING DUPLICATES")

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().copy()

print("Duplicates Removed:", duplicate_count)

# ==========================================
# 4. HANDLE MISSING VALUES
# ==========================================

print("\n2. HANDLING MISSING VALUES")

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Exclude Round-Trip Time because
# more than 90% of its values are missing
df = df.drop(columns=["Round-Trip Time [ms]"])

# Fill missing location information
df["Region"] = df["Region"].fillna("Unknown")
df["City"] = df["City"].fillna("Unknown")

# Fill missing device type if present
df["Device Type"] = df["Device Type"].fillna("Unknown")

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

# ==========================================
# 5. CLEAN TEXT FIELDS
# ==========================================

print("\n3. CLEANING TEXT VALUES")

text_columns = [
    "IP Address",
    "Country",
    "Region",
    "City",
    "User Agent String",
    "Browser Name and Version",
    "OS Name and Version",
    "Device Type"
]

for column in text_columns:
    df[column] = (
        df[column]
        .astype("string")
        .str.strip()
    )

# Normalize device type
df["Device Type"] = df["Device Type"].str.title()

print("Text normalization completed.")

# ==========================================
# 6. CONVERT TIMESTAMP
# ==========================================

print("\n4. CONVERTING TIMESTAMP")

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"],
    errors="coerce",
    utc=True
)

invalid_timestamps = df["Login Timestamp"].isna().sum()

print("Invalid Timestamps:", invalid_timestamps)

# Remove records without valid timestamps
df = df.dropna(subset=["Login Timestamp"]).copy()

# ==========================================
# 7. VALIDATE IP ADDRESSES
# ==========================================

print("\n5. VALIDATING IP ADDRESSES")

def validate_ip(ip):
    try:
        ipaddress.ip_address(str(ip))
        return True
    except ValueError:
        return False

df["IP_Valid"] = df["IP Address"].apply(validate_ip)

invalid_ips = (~df["IP_Valid"]).sum()

print("Invalid IP Addresses:", invalid_ips)

# Retain validity flag for analysis.
# Do not silently discard records.

# ==========================================
# 8. CHECK BOOLEAN COLUMNS
# ==========================================

print("\n6. CHECKING BOOLEAN VALUES")

boolean_columns = [
    "Login Successful",
    "Is Attack IP",
    "Is Account Takeover"
]

for column in boolean_columns:
    df[column] = df[column].astype("boolean")

# ==========================================
# 9. REMOVE UNNECESSARY INDEX COLUMN
# ==========================================

df = df.drop(columns=["index"])

# ==========================================
# 10. SAVE CLEANED DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 11. GENERATE CLEANING REPORT
# ==========================================

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

report = pd.DataFrame({
    "Metric": [
        "Original Records",
        "Final Records",
        "Duplicate Records Removed",
        "Invalid Timestamps",
        "Invalid IP Addresses",
        "Final Columns"
    ],
    "Value": [
        original_rows,
        len(df),
        duplicate_count,
        invalid_timestamps,
        invalid_ips,
        len(df.columns)
    ]
})

report.to_csv(REPORT_FILE, index=False)

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED")
print("=" * 60)

print("Original Records:", original_rows)
print("Cleaned Records:", len(df))
print("Removed Duplicates:", duplicate_count)
print("Invalid Timestamps:", invalid_timestamps)
print("Invalid IP Addresses:", invalid_ips)

print("\nFinal Dataset Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nCleaned Dataset Saved:")
print(OUTPUT_FILE)

print("\nCleaning Report Saved:")
print(REPORT_FILE)
