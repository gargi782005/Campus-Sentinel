
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
RESULTS_DIR = BASE_DIR / "results"

# Load validation dataset and saved model
val_df = pd.read_csv(DATA_DIR / "validation.csv")
model = joblib.load(MODEL_PATH)

TARGET = "Is Account Takeover"

numeric_features = [
    "Login Hour",
    "Is Weekend",
    "Is Night Login",
    "User Previous Attempts",
    "User Previous Failed Logins",
    "User Previous Success Logins",
    "User Previous Failure Rate",
    "User Time Since Previous Login",
    "Is New IP Compared to Previous Login",
    "Is New Browser Compared to Previous Login",
    "Is New OS Compared to Previous Login",
    "IP Previous Attempts",
    "IP Previous Failed Logins"
]

categorical_features = [
    "Login Day",
    "Device Type",
    "Country",
    "Browser Name and Version",
    "OS Name and Version"
]

features = numeric_features + categorical_features

X_val = val_df[features]
y_val = val_df[TARGET].astype(int)

# Get probability scores
probabilities = model.predict_proba(X_val)[:, 1]

# Compare different thresholds
thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "True Positives": tp,
        "False Positives": fp,
        "False Negatives": fn,
        "True Negatives": tn
    })

results_df = pd.DataFrame(results)

# Select threshold with highest validation F1
best_row = results_df.loc[
    results_df["F1 Score"].idxmax()
]

results_df.to_csv(
    RESULTS_DIR / "threshold_comparison.csv",
    index=False
)

print("\nTHRESHOLD COMPARISON")
print(results_df.round(4).to_string(index=False))

print("\nBEST VALIDATION THRESHOLD")
print(best_row.to_string())

print("\nThreshold analysis completed!")
print("Results saved in results/threshold_comparison.csv")
