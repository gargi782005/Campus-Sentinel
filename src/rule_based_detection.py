
import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "dataset", "processed", "test.csv"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

WINDOW = pd.Timedelta(minutes=10)

# --------------------------------------------------
# 2. LOAD TEST DATA
# --------------------------------------------------

print("\nLoading test dataset...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Login Timestamp",
    "User ID",
    "IP Address",
    "Login Successful",
    "Is Account Takeover",
    "Is Night Login",
    "Is New IP Compared to Previous Login",
    "Is New Browser Compared to Previous Login",
    "Is New OS Compared to Previous Login"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

print("Original dataset shape:", df.shape)

# --------------------------------------------------
# 3. CLEAN DATA TYPES
# --------------------------------------------------

def to_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes"])
    )

df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"],
    errors="coerce",
    utc=True
)

df = df.dropna(
    subset=["Login Timestamp", "User ID", "IP Address"]
).copy()

for col in [
    "Login Successful",
    "Is Account Takeover",
    "Is Night Login",
    "Is New IP Compared to Previous Login",
    "Is New Browser Compared to Previous Login",
    "Is New OS Compared to Previous Login"
]:
    df[col] = to_bool(df[col])

df["User ID"] = df["User ID"].astype(str)
df["IP Address"] = df["IP Address"].astype(str)

df = df.sort_values("Login Timestamp").reset_index(drop=True)

df["Login Failed"] = ~df["Login Successful"]

print("Cleaned dataset shape:", df.shape)

# --------------------------------------------------
# 4. CALCULATE PREVIOUS FAILURES IN LAST 10 MINUTES
# --------------------------------------------------

def calculate_previous_failures(data, group_column):

    result = pd.Series(0, index=data.index, dtype="int64")

    for _, group in data.groupby(group_column, sort=False):

        group = group.sort_values("Login Timestamp")

        timestamps = group["Login Timestamp"].astype("int64").to_numpy()

        failed_timestamps = group.loc[
            group["Login Failed"], "Login Timestamp"
        ].astype("int64").to_numpy()

        current_counts = []

        for timestamp in timestamps:

            start_time = timestamp - WINDOW.value

            left = np.searchsorted(
                failed_timestamps, start_time, side="left"
            )

            right = np.searchsorted(
                failed_timestamps, timestamp, side="left"
            )

            current_counts.append(right - left)

        result.loc[group.index] = current_counts

    return result


print("\nCalculating user-based failure counts...")

df["User Failures in Previous 10 Min"] = (
    calculate_previous_failures(df, "User ID")
)

print("Calculating IP-based failure counts...")

df["IP Failures in Previous 10 Min"] = (
    calculate_previous_failures(df, "IP Address")
)

# --------------------------------------------------
# 5. RULE-BASED DETECTION
# --------------------------------------------------

# Rule 1: Successful login after 3 or more failures
# from the same user in the previous 10 minutes.

df["Rule Repeated Failure Then Success"] = (
    df["Login Successful"]
    & (df["User Failures in Previous 10 Min"] >= 3)
)

# Rule 2: 5 or more previous failures from the same IP
# in the previous 10 minutes.

df["Rule Repeated IP Failures"] = (
    df["IP Failures in Previous 10 Min"] >= 5
)

# Rule 3: Successful login during night hours
# with a new IP address.

df["Rule Night Login With New IP"] = (
    df["Login Successful"]
    & df["Is Night Login"]
    & df["Is New IP Compared to Previous Login"]
)

# Rule 4: Successful login at night with a new
# browser or operating system.

df["Rule Night Login With New Device Characteristics"] = (
    df["Login Successful"]
    & df["Is Night Login"]
    & (
        df["Is New Browser Compared to Previous Login"]
        | df["Is New OS Compared to Previous Login"]
    )
)

# Any one of the above rules flags the event.
rule_columns = [
    "Rule Repeated Failure Then Success",
    "Rule Repeated IP Failures",
    "Rule Night Login With New IP",
    "Rule Night Login With New Device Characteristics"
]

df["Rule Based Suspicious"] = df[rule_columns].any(axis=1)

# --------------------------------------------------
# 6. ASSIGN RISK LEVEL
# --------------------------------------------------

df["Risk Level"] = "Low"

df.loc[
    df["Rule Night Login With New IP"]
    | df["Rule Night Login With New Device Characteristics"],
    "Risk Level"
] = "Medium"

df.loc[
    df["Rule Repeated IP Failures"],
    "Risk Level"
] = "High"

df.loc[
    df["Rule Repeated Failure Then Success"],
    "Risk Level"
] = "Critical"

# --------------------------------------------------
# 7. USER-LEVEL ANALYSIS
# --------------------------------------------------

user_summary = df.groupby("User ID").agg(
    Total_Login_Attempts=("User ID", "size"),
    Failed_Logins=("Login Failed", "sum"),
    Successful_Logins=("Login Successful", "sum"),
    Suspicious_Events=("Rule Based Suspicious", "sum"),
    Maximum_Failures_Within_10_Min=(
        "User Failures in Previous 10 Min", "max"
    )
).reset_index()

user_summary = user_summary.sort_values(
    ["Suspicious_Events", "Failed_Logins"],
    ascending=False
)

# --------------------------------------------------
# 8. IP-LEVEL ANALYSIS
# --------------------------------------------------

ip_summary = df.groupby("IP Address").agg(
    Total_Login_Attempts=("IP Address", "size"),
    Failed_Logins=("Login Failed", "sum"),
    Successful_Logins=("Login Successful", "sum"),
    Suspicious_Events=("Rule Based Suspicious", "sum"),
    Maximum_Failures_Within_10_Min=(
        "IP Failures in Previous 10 Min", "max"
    )
).reset_index()

ip_summary = ip_summary.sort_values(
    ["Suspicious_Events", "Failed_Logins"],
    ascending=False
)

# --------------------------------------------------
# 9. EVALUATE RULE-BASED DETECTION
# --------------------------------------------------

y_true = df["Is Account Takeover"].astype(int)
y_pred = df["Rule Based Suspicious"].astype(int)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

metrics = pd.DataFrame([{
    "Method": "Rule-Based Detection",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "True Positives": tp,
    "False Positives": fp,
    "True Negatives": tn,
    "False Negatives": fn
}])

# --------------------------------------------------
# 10. SAVE OUTPUTS
# --------------------------------------------------

event_output = os.path.join(
    RESULTS_DIR, "rule_based_test_predictions.csv"
)

user_output = os.path.join(
    RESULTS_DIR, "rule_based_user_summary.csv"
)

ip_output = os.path.join(
    RESULTS_DIR, "rule_based_ip_summary.csv"
)

metrics_output = os.path.join(
    RESULTS_DIR, "rule_based_metrics.csv"
)

df.to_csv(event_output, index=False)
user_summary.to_csv(user_output, index=False)
ip_summary.to_csv(ip_output, index=False)
metrics.to_csv(metrics_output, index=False)

# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== RULE-BASED DETECTION RESULTS ==========")

print("\nTotal login events:", len(df))
print("Actual account takeover records:", int(y_true.sum()))
print("Events flagged as suspicious:", int(y_pred.sum()))

print("\nRule-wise detection counts:")

for col in rule_columns:
    print(f"{col}: {int(df[col].sum())}")

print("\nEvaluation Metrics:")
print(metrics.to_string(index=False))

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

print("\nTop 10 Suspicious Users:")
print(user_summary.head(10).to_string(index=False))

print("\nTop 10 Suspicious IP Addresses:")
print(ip_summary.head(10).to_string(index=False))

print("\nFiles saved successfully:")
print(event_output)
print(user_output)
print(ip_output)
print(metrics_output)
