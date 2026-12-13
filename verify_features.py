
import pandas as pd

df = pd.read_csv(
    "dataset/processed/rba_features.csv"
)

print("Feature Dataset Shape:", df.shape)

print("\nAll Columns:")
print(df.columns.tolist())

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nAccount Takeover Distribution:")
print(df["Is Account Takeover"].value_counts())

print("\nFirst Five Records:")
print(df.head())
