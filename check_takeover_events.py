
import pandas as pd

df = pd.read_csv("dataset/processed/test.csv")

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"],
    utc=True,
    errors="coerce"
)

for col in ["Login Successful", "Is Account Takeover"]:
    df[col] = (
        df[col].astype(str).str.lower()
        .isin(["true", "1", "yes"])
    )

print("\n========== TAKEOVER EVENT INVESTIGATION ==========")

print("\n1. Overall takeover label counts:")
print(df["Is Account Takeover"].value_counts())

print("\n2. Takeover labels by login status:")
print(
    pd.crosstab(
        df["Login Successful"],
        df["Is Account Takeover"],
        rownames=["Login Successful"],
        colnames=["Account Takeover"]
    )
)

print("\n3. Positive takeover records:")
positive = df[df["Is Account Takeover"] == True].copy()

print("Positive records:", len(positive))

columns = [
    "Login Timestamp",
    "User ID",
    "IP Address",
    "Login Successful",
    "Country",
    "Browser Name and Version",
    "OS Name and Version",
    "Is Account Takeover"
]

print(positive[columns].head(25).to_string(index=False))

print("\n4. Positive records grouped by user:")
print(
    positive.groupby("User ID").size()
    .sort_values(ascending=False)
    .head(15)
)

print("\nInvestigation completed.")
