import pandas as pd

file_path = "dataset/processed/rba_selected_users.csv"

df = pd.read_csv(file_path, low_memory=False)

print("Dataset Shape:", df.shape)

print("\nLogin Status:")
print(df["Login Successful"].value_counts())

print("\nAccount Takeover:")
print(df["Is Account Takeover"].value_counts())

print("\nUnique Users:")
print(df["User ID"].nunique())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFirst Five Records:")
print(df.head())