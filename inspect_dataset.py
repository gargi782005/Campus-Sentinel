
import pandas as pd
from pathlib import Path

# Dataset path
file_path = Path("dataset/raw/rba-dataset.csv")

print("=" * 60)
print("CAMPUS WIFI LOGIN ABUSE DETECTION")
print("DATASET INSPECTION")
print("=" * 60)

# Check file existence
if not file_path.exists():
    print("Dataset not found!")
    exit()

# File size
file_size = file_path.stat().st_size / (1024 ** 3)

print(f"\nFile Size: {file_size:.2f} GB")

# Read only first 1000 records
print("\nLoading first 1000 records...")

df = pd.read_csv(
    file_path,
    nrows=1000,
    low_memory=False
)

# 1. Dataset shape
print("\n1. DATASET SHAPE")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# 2. Column names
print("\n2. COLUMN NAMES")
print(df.columns.tolist())

# 3. First five records
print("\n3. FIRST FIVE RECORDS")
print(df.head())

# 4. Data types
print("\n4. DATA TYPES")
print(df.dtypes)

# 5. Missing values
print("\n5. MISSING VALUES")
print(df.isnull().sum())

# 6. Duplicate records
print("\n6. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 7. Unique values
print("\n7. UNIQUE VALUES")
for column in df.columns:
    print(column, ":", df[column].nunique())

# 8. Summary
print("\n8. DATASET SUMMARY")
print(df.info())

print("\nINSPECTION COMPLETED!")
