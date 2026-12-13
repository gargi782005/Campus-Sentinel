
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# ------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ------------------------------------------------
# 2. LOAD DATASETS
# ------------------------------------------------

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

TARGET = "Is Account Takeover"

# ------------------------------------------------
# 3. SELECT FEATURES
# ------------------------------------------------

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

# ------------------------------------------------
# 4. PREPARE X AND Y
# ------------------------------------------------

X_train = train_df[features].copy()
y_train = train_df[TARGET].astype(int)

X_val = val_df[features].copy()
y_val = val_df[TARGET].astype(int)

X_test = test_df[features].copy()
y_test = test_df[TARGET].astype(int)

print("Training Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)

print("\nTraining Positive Records:", y_train.sum())
print("Validation Positive Records:", y_val.sum())
print("Testing Positive Records:", y_test.sum())

# ------------------------------------------------
# 5. PREPROCESSING
# ------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ------------------------------------------------
# 6. DEFINE MODELS
# ------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

# ------------------------------------------------
# 7. TRAIN AND VALIDATE MODELS
# ------------------------------------------------

results = []
trained_models = {}

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    # Validation predictions
    val_predictions = pipeline.predict(X_val)
    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    precision = precision_score(
        y_val, val_predictions, zero_division=0
    )

    recall = recall_score(
        y_val, val_predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    pr_auc = average_precision_score(
        y_val, val_probabilities
    )

    roc_auc = roc_auc_score(
        y_val, val_probabilities
    )

    accuracy = accuracy_score(
        y_val, val_predictions
    )

    print("\nValidation Results:", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("PR-AUC:", round(pr_auc, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = pipeline

# ------------------------------------------------
# 8. SAVE VALIDATION COMPARISON
# ------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULTS_DIR / "model_comparison_validation.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

# ------------------------------------------------
# 9. SELECT BEST MODEL BY PR-AUC
# ------------------------------------------------

best_model_name = results_df.sort_values(
    "PR-AUC", ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

print("\nBest Model:", best_model_name)
print("Saved model:", MODEL_DIR / "best_model.joblib")

# ------------------------------------------------
# 10. TEST BEST MODEL ONCE
# ------------------------------------------------

test_predictions = best_model.predict(X_test)
test_probabilities = best_model.predict_proba(X_test)[:, 1]

print("\nFINAL TEST RESULTS")
print("Selected Model:", best_model_name)

print(
    "\nClassification Report:\n",
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nTest PR-AUC:",
      round(average_precision_score(
          y_test, test_probabilities
      ), 4))

print("Test ROC-AUC:",
      round(roc_auc_score(
          y_test, test_probabilities
      ), 4))

# Save test predictions for analysis
test_output = test_df[
    ["User ID", "Login Timestamp", TARGET]
].copy()

test_output["Predicted Takeover"] = test_predictions
test_output["Takeover Probability"] = test_probabilities

test_output.to_csv(
    RESULTS_DIR / "test_predictions.csv",
    index=False
)

print("\nMODEL TRAINING COMPLETED!")

