
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

print("Loading test dataset...")

df = pd.read_csv(
    "dataset/processed/test.csv",
    dtype={"User ID": "string"}
)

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
    subset=["Login Timestamp", "User ID", "IP Address"]
)

df = df.sort_values(
    ["User ID", "Login Timestamp"]
).reset_index(drop=True)

print("Dataset shape:", df.shape)

# --------------------------------------------------
# 2. ANALYZE FAILURE-TO-SUCCESS SEQUENCES
# --------------------------------------------------

WINDOW_MINUTES = 10

sequence_records = []

print("\nAnalyzing login sequences...")

for user_id, group in df.groupby("User ID", sort=False):

    group = group.reset_index(drop=True)

    for i in range(len(group)):

        current = group.iloc[i]

        # We only analyze successful logins
        if not current["Login Successful"]:
            continue

        current_time = current["Login Timestamp"]

        previous = group.iloc[:i]

        # Failed logins within the previous 10 minutes
        time_difference = (
            current_time - previous["Login Timestamp"]
        ).dt.total_seconds() / 60

        recent_failures = previous[
            (~previous["Login Successful"]) &
            (time_difference >= 0) &
            (time_difference <= WINDOW_MINUTES)
        ]

        if recent_failures.empty:
            continue

        last_failure = recent_failures.iloc[-1]

        # Previous successful login for device comparison
        previous_successes = previous[
            previous["Login Successful"]
        ]

        if not previous_successes.empty:

            last_success = previous_successes.iloc[-1]

            new_ip = (
                str(current["IP Address"]) !=
                str(last_success["IP Address"])
            )

            new_browser = (
                str(current["Browser Name and Version"]) !=
                str(last_success["Browser Name and Version"])
            )

            new_os = (
                str(current["OS Name and Version"]) !=
                str(last_success["OS Name and Version"])
            )

        else:
            new_ip = False
            new_browser = False
            new_os = False

        sequence_records.append({

            "User ID": user_id,

            "Login Timestamp": current_time,

            "Failed Login Timestamp": (
                last_failure["Login Timestamp"]
            ),

            "IP Address": current["IP Address"],

            "Failed Login IP": last_failure["IP Address"],

            "Recent Failed Login Count": len(recent_failures),

            "Time Gap Minutes": round(
                (
                    current_time -
                    last_failure["Login Timestamp"]
                ).total_seconds() / 60,
                2
            ),

            "New IP Compared to Previous Success": new_ip,

            "New Browser Compared to Previous Success": new_browser,

            "New OS Compared to Previous Success": new_os,

            "Is Account Takeover": current["Is Account Takeover"]

        })

# --------------------------------------------------
# 3. CREATE SEQUENCE DATAFRAME
# --------------------------------------------------

sequences = pd.DataFrame(sequence_records)

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

sequence_path = (
    output_dir / "login_failure_success_sequences.csv"
)

sequences.to_csv(sequence_path, index=False)

print("\n========== SEQUENCE ANALYSIS ==========")

print("Failure-to-success sequences:", len(sequences))

if not sequences.empty:

    print(
        "\nSequences with 3 or more recent failures:",
        (
            sequences["Recent Failed Login Count"] >= 3
        ).sum()
    )

    print(
        "Sequences with new IP:",
        sequences[
            "New IP Compared to Previous Success"
        ].sum()
    )

    print(
        "Sequences with new browser:",
        sequences[
            "New Browser Compared to Previous Success"
        ].sum()
    )

    print(
        "Sequences with new OS:",
        sequences[
            "New OS Compared to Previous Success"
        ].sum()
    )

    # --------------------------------------------------
    # 4. USER-LEVEL SUMMARY
    # --------------------------------------------------

    user_summary = sequences.groupby(
        "User ID"
    ).agg(
        Failure_Success_Sequences=("User ID", "size"),
        Maximum_Recent_Failures=(
            "Recent Failed Login Count", "max"
        ),
        New_IP_Sequences=(
            "New IP Compared to Previous Success", "sum"
        ),
        New_Browser_Sequences=(
            "New Browser Compared to Previous Success", "sum"
        ),
        New_OS_Sequences=(
            "New OS Compared to Previous Success", "sum"
        ),
        Takeover_Labels=("Is Account Takeover", "sum")
    ).reset_index()

    user_summary.to_csv(
        output_dir / "login_sequence_user_summary.csv",
        index=False
    )

    # --------------------------------------------------
    # 5. IP-LEVEL SUMMARY
    # --------------------------------------------------

    ip_summary = sequences.groupby(
        "IP Address"
    ).agg(
        Failure_Success_Sequences=("IP Address", "size"),
        Unique_Users=("User ID", "nunique"),
        Maximum_Recent_Failures=(
            "Recent Failed Login Count", "max"
        )
    ).reset_index()

    ip_summary.to_csv(
        output_dir / "login_sequence_ip_summary.csv",
        index=False
    )

    print("\nTop 10 users by sequence count:")

    print(
        user_summary.sort_values(
            "Failure_Success_Sequences",
            ascending=False
        ).head(10).to_string(index=False)
    )

    print("\nTop 10 IP addresses by sequence count:")

    print(
        ip_summary.sort_values(
            "Failure_Success_Sequences",
            ascending=False
        ).head(10).to_string(index=False)
    )

else:

    print("No qualifying sequences found.")

print("\nFiles saved:")
print("1. results/login_failure_success_sequences.csv")
print("2. results/login_sequence_user_summary.csv")
print("3. results/login_sequence_ip_summary.csv")

print("\nLogin sequence analysis completed.")
