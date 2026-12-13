
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best_model.joblib")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Load trained model
print("Loading Random Forest model...")

pipeline = joblib.load(MODEL_PATH)

# 2. Find the Random Forest estimator
steps = list(pipeline.named_steps.values())

rf_model = next(
    (step for step in reversed(steps)
     if hasattr(step, "feature_importances_")),
    None
)

if rf_model is None:
    raise ValueError("Random Forest estimator not found in the saved model.")

# 3. Find the preprocessing transformer
preprocessor = next(
    (step for step in steps
     if hasattr(step, "get_feature_names_out")),
    None
)

if preprocessor is None:
    raise ValueError("Preprocessor with feature names was not found.")

# 4. Extract transformed feature names
transformed_features = preprocessor.get_feature_names_out()

importances = rf_model.feature_importances_

if len(transformed_features) != len(importances):
    raise ValueError("Feature names and importance scores do not match.")

# 5. Get original input feature names
original_features = list(preprocessor.feature_names_in_)

# 6. Group one-hot encoded categories
importance_data = []

for feature, importance in zip(transformed_features, importances):

    # Remove transformer prefixes such as num__ and cat__
    clean_feature = feature.split("__", 1)[-1]

    # Match transformed features to original input columns
    matching_features = [
        col for col in original_features
        if clean_feature == col or clean_feature.startswith(col + "_")
    ]

    if matching_features:
        original_name = max(matching_features, key=len)
    else:
        original_name = clean_feature

    importance_data.append({
        "Feature": original_name,
        "Importance": importance
    })

# 7. Combine importance of categories belonging to one feature
importance_df = pd.DataFrame(importance_data)

importance_df = (
    importance_df.groupby("Feature", as_index=False)["Importance"]
    .sum()
    .sort_values(by="Importance", ascending=False)
    .reset_index(drop=True)
)

# 8. Display feature importance
print("\nRANDOM FOREST FEATURE IMPORTANCE")
print(importance_df.to_string(index=False))

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

# 9. Save CSV
csv_path = os.path.join(
    RESULTS_DIR, "feature_importance.csv"
)

importance_df.to_csv(csv_path, index=False)

# 10. Create top 15 feature importance chart
top_features = importance_df.head(15).sort_values(
    by="Importance", ascending=True
)

plt.figure(figsize=(11, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Top 15 Random Forest Feature Importances")

plt.tight_layout()

chart_path = os.path.join(
    RESULTS_DIR, "feature_importance.png"
)

plt.savefig(chart_path, dpi=300, bbox_inches="tight")
plt.show()

print("\nFeature importance analysis completed!")
print("CSV saved:", csv_path)
print("Chart saved:", chart_path)
