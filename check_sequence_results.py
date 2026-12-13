
import pandas as pd

df = pd.read_csv(
    "results/login_failure_success_sequences.csv"
)

# Normalize takeover labels
df["Is Account Takeover"] = (
    df["Is Account Takeover"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
)

print("\n========== TAKEOVER LABEL ANALYSIS ==========")

print("Total sequences:", len(df))

print("\nTakeover label distribution:")
print(df["Is Account Takeover"].value_counts())

print(
    "\nTakeover-positive sequences:",
    df["Is Account Takeover"].sum()
)

print(
    "\nUnique users in sequences:",
    df["User ID"].nunique()
)

print("\nRisk signal overlap:")

signals = {
    "3 or more failures": (
        df["Recent Failed Login Count"] >= 3
    ),
    "New IP": df["New IP Compared to Previous Success"],
    "New Browser": df["New Browser Compared to Previous Success"],
    "New OS": df["New OS Compared to Previous Success"]
}

for name, condition in signals.items():
    print(f"{name}: {condition.sum()}")

combined = (
    (df["Recent Failed Login Count"] >= 3) |
    df["New IP Compared to Previous Success"] |
    df["New Browser Compared to Previous Success"] |
    df["New OS Compared to Previous Success"]
)

print("\nSequences with at least one risk signal:", combined.sum())

print(
    "Takeover labels among sequences with risk signals:",
    df.loc[combined, "Is Account Takeover"].sum()
)

print("\nTakeover-positive sequence examples:")

print(
    df[df["Is Account Takeover"]].head(10).to_string(index=False)
)
