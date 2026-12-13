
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

positive = df[df["Is Account Takeover"]].copy()

print("\n========== TAKEOVER PATTERN ANALYSIS ==========")

print("\n1. Takeover records by country:")
print(positive["Country"].value_counts().head(10))

print("\n2. Takeover records by device type:")
print(positive["Device Type"].value_counts())

print("\n3. Takeover records by login hour:")
print(positive["Login Hour"].value_counts().sort_index())

print("\n4. Night login distribution:")
print(positive["Is Night Login"].value_counts())

print("\n5. Attack IP distribution:")
print(positive["Is Attack IP"].value_counts())

print("\n6. Previous login IP change:")
print(
    positive["Is New IP Compared to Previous Login"].value_counts()
)

print("\n7. Previous login browser change:")
print(
    positive["Is New Browser Compared to Previous Login"].value_counts()
)

print("\n8. Previous login OS change:")
print(
    positive["Is New OS Compared to Previous Login"].value_counts()
)

print("\n9. Previous user failed login statistics:")
print(
    positive["User Previous Failed Logins"].describe()
)

print("\n10. Takeover records by month:")
print(
    positive["Login Timestamp"]
    .dt.to_period("M")
    .value_counts()
    .sort_index()
)

print("\nTakeover pattern analysis completed.")
