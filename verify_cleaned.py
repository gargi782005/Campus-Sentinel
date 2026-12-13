import pandas as pd

df = pd.read_csv(
    "dataset/processed/rba_cleaned.csv"
)

print("Cleaned Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nLogin Status:")
print(df["Login Successful"].value_counts())

print("\nAccount Takeover:")
print(df["Is Account Takeover"].value_counts())

print("\nFirst Five Records:")
print(df.head())