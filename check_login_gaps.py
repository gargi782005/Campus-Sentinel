
import pandas as pd

print("Loading test dataset...")

df = pd.read_csv("dataset/processed/test.csv")

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"],
    utc=True,
    errors="coerce"
)

df["Login Successful"] = (
    df["Login Successful"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
)

df = df.dropna(
    subset=["Login Timestamp", "User ID"]
)

df = df.sort_values(
    ["User ID", "Login Timestamp"]
)

gaps = []

print("Checking failure-to-success time gaps...")

for user_id, group in df.groupby("User ID"):

    group = group.reset_index(drop=True)

    for i in range(len(group)):

        if group.loc[i, "Login Successful"]:

            previous_failures = group[
                (group.index < i) &
                (~group["Login Successful"])
            ]

            if not previous_failures.empty:

                last_failure_time = previous_failures[
                    "Login Timestamp"
                ].iloc[-1]

                success_time = group.loc[
                    i, "Login Timestamp"
                ]

                gap = (
                    success_time - last_failure_time
                ).total_seconds() / 60

                gaps.append(gap)

print("\n========== TIME GAP ANALYSIS ==========")

print("Success logins with previous failures:", len(gaps))

if gaps:

    s = pd.Series(gaps)

    print("\nTime gap statistics (minutes):")
    print(s.describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    ))

    print("\nSequences within different windows:")

    for minutes in [10, 30, 60, 360, 1440]:

        print(
            f"Within {minutes} minutes: "
            f"{(s <= minutes).sum()}"
        )

else:

    print("No previous failure events found.")
