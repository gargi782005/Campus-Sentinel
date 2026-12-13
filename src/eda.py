
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "processed" / "rba_cleaned.csv"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

# Convert timestamp into datetime
df["Login Timestamp"] = pd.to_datetime(
    df["Login Timestamp"], errors="coerce", utc=True
)

# Extract time features
df["Login Hour"] = df["Login Timestamp"].dt.hour
df["Login Day"] = df["Login Timestamp"].dt.day_name()

sns.set_theme(style="whitegrid")

# 1. Login success vs failure
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Login Successful")
plt.title("Successful vs Failed Login Attempts")
plt.xlabel("Login Successful")
plt.ylabel("Number of Attempts")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "login_status.png")
plt.show()

# 2. Account takeover distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Is Account Takeover")
plt.title("Account Takeover Distribution")
plt.xlabel("Account Takeover")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "account_takeover.png")
plt.show()

# 3. Attack IP distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Is Attack IP")
plt.title("Attack IP Distribution")
plt.xlabel("Is Attack IP")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "attack_ip.png")
plt.show()

# 4. Login activity by hour
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="Login Hour")
plt.title("Login Activity by Hour")
plt.xlabel("Hour of Day (UTC)")
plt.ylabel("Number of Attempts")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "login_by_hour.png")
plt.show()

# 5. Login activity by day
plt.figure(figsize=(9, 5))
day_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]
sns.countplot(data=df, x="Login Day", order=day_order)
plt.title("Login Activity by Day")
plt.xticks(rotation=30)
plt.xlabel("Day")
plt.ylabel("Number of Attempts")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "login_by_day.png")
plt.show()

# 6. Device type distribution
plt.figure(figsize=(9, 5))
sns.countplot(
    data=df,
    y="Device Type",
    order=df["Device Type"].value_counts().index
)
plt.title("Login Activity by Device Type")
plt.xlabel("Number of Attempts")
plt.ylabel("Device Type")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "device_type.png")
plt.show()

# 7. Top 10 users with failed logins
failed_logins = (
    df[df["Login Successful"] == False]
    .groupby("User ID")
    .size()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 5))
failed_logins.plot(kind="bar")
plt.title("Top 10 Users with Failed Login Attempts")
plt.xlabel("User ID")
plt.ylabel("Failed Login Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "top_failed_users.png")
plt.show()

# 8. Top 10 countries by login attempts
top_countries = df["Country"].value_counts().head(10)

plt.figure(figsize=(10, 5))
top_countries.plot(kind="bar")
plt.title("Top 10 Countries by Login Attempts")
plt.xlabel("Country")
plt.ylabel("Login Attempts")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "top_countries.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Total records:", len(df))
print("\nAccount Takeover Counts:")
print(df["Is Account Takeover"].value_counts())
print("\nLogin Status Counts:")
print(df["Login Successful"].value_counts())
print("\nTop 10 Users with Failed Logins:")
print(failed_logins)
print("\nCharts saved inside the results folder.")
