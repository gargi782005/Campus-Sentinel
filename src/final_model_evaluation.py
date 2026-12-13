
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ---------------------------------------
# 1. PATHS
# ---------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
RESULTS_DIR = BASE_DIR / "results"

# Threshold selected using validation data
THRESHOLD = 0.80

# ---------------------------------------
# 2. LOAD MODEL AND TEST DATA
# ---------------------------------------

model = joblib.load(MODEL_PATH)

test_df = pd.read_csv(DATA_DIR / "test.csv")

TARGET = "Is Account Takeover"

# ---------------------------------------
# 3. SELECT FEATURES
# ---------------------------------------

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

X_test = test_df[features]
y_test = test_df[TARGET].astype(int)

# ---------------------------------------
# 4. PREDICT PROBABILITIES
# ---------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
predictions = (
    probabilities >= THRESHOLD
).astype(int)

# ---------------------------------------
# 5. CALCULATE METRICS
# ---------------------------------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

pr_auc = average_precision_score(
    y_test, probabilities
)

roc_auc = roc_auc_score(
    y_test, probabilities
)

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()

# ---------------------------------------
# 6. DISPLAY RESULTS
# ---------------------------------------

print("\nFINAL TEST EVALUATION")
print("Selected Model: Random Forest")
print("Selected Threshold:", THRESHOLD)

print("\nAccuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nCONFUSION MATRIX")
print([[tn, fp], [fn, tp]])

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

# ---------------------------------------
# 7. SAVE RESULTS
# ---------------------------------------

summary = pd.DataFrame([{
    "Model": "Random Forest",
    "Threshold": THRESHOLD,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "PR-AUC": pr_auc,
    "ROC-AUC": roc_auc,
    "True Negatives": tn,
    "False Positives": fp,
    "False Negatives": fn,
    "True Positives": tp
}])

summary.to_csv(
    RESULTS_DIR / "final_model_results.csv",
    index=False
)

test_output = test_df[
    ["User ID", "Login Timestamp", TARGET]
].copy()

test_output["Predicted Takeover"] = predictions
test_output["Takeover Probability"] = probabilities

test_output.to_csv(
    RESULTS_DIR / "final_test_predictions.csv",
    index=False
)

print("\nFinal results saved successfully!")
