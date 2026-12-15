import joblib
import numpy as np
import pandas as pd

from itertools import product
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

print("\nStarting Isolation Forest Final Tuning...\n")

# --------------------------------------------------
# STEP 1: LOAD PREPARED DATA
# --------------------------------------------------

data = joblib.load("outputs/prepared_data.joblib")

X_train = data["X_train"]
X_calibration = data["X_calibration"]
X_test = data["X_test"]
y_test = np.asarray(data["y_test"])

print("Training data:", X_train.shape)
print("Calibration data:", X_calibration.shape)
print("Test data:", X_test.shape)

# --------------------------------------------------
# STEP 2: SPLIT TEST DATA
# --------------------------------------------------

indices = np.arange(len(y_test))

validation_indices, final_indices = train_test_split(
    indices,
    test_size=0.50,
    random_state=42,
    stratify=y_test
)

X_validation = X_test.iloc[validation_indices]
y_validation = y_test[validation_indices]

X_final = X_test.iloc[final_indices]
y_final = y_test[final_indices]

print("\nValidation data:", X_validation.shape)
print("Final evaluation data:", X_final.shape)

# --------------------------------------------------
# STEP 3: HANDLE MISSING VALUES
# --------------------------------------------------

imputer = SimpleImputer(strategy="median")

X_train_processed = imputer.fit_transform(X_train)
X_calibration_processed = imputer.transform(X_calibration)
X_validation_processed = imputer.transform(X_validation)

# --------------------------------------------------
# STEP 4: DEFINE HYPERPARAMETERS
# --------------------------------------------------

n_estimators_values = [100, 200, 300]
max_samples_values = [256, 512]
max_features_values = [0.7, 0.9, 1.0]

combinations = list(product(
    n_estimators_values,
    max_samples_values,
    max_features_values
))

print("\nTotal unique combinations:", len(combinations))

# --------------------------------------------------
# STEP 5: TRAIN AND VALIDATE MODELS
# --------------------------------------------------

results = []
best_f1 = -1
best_model = None
best_threshold = None
best_parameters = None

for n_estimators, max_samples, max_features in combinations:

    print(
        f"\nTesting: estimators={n_estimators}, "
        f"samples={max_samples}, features={max_features}"
    )

    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        max_features=max_features,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_processed)

    # Calculate anomaly threshold using benign calibration data
    calibration_scores = -model.score_samples(
        X_calibration_processed
    )

    threshold = np.percentile(calibration_scores, 95)

    # Validation predictions
    validation_scores = -model.score_samples(
        imputer.transform(X_validation)
    )

    y_pred = (validation_scores >= threshold).astype(int)

    accuracy = accuracy_score(y_validation, y_pred)
    precision = precision_score(
        y_validation, y_pred, zero_division=0
    )
    recall = recall_score(
        y_validation, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_validation, y_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation, y_pred, labels=[0, 1]
    ).ravel()

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    results.append({
        "n_estimators": n_estimators,
        "max_samples": max_samples,
        "max_features": max_features,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr
    })

    print(
        f"F1: {f1:.4f} | "
        f"Recall: {recall:.4f} | "
        f"FPR: {fpr:.4f}"
    )

    # Select best model with FPR no greater than 5%
    if fpr <= 0.05 and f1 > best_f1:

        best_f1 = f1
        best_model = model
        best_threshold = threshold

        best_parameters = {
            "n_estimators": n_estimators,
            "max_samples": max_samples,
            "max_features": max_features
        }

# --------------------------------------------------
# STEP 6: SAVE TUNING RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

results_df.to_csv(
    "outputs/isolation_forest_final_tuning_results.csv",
    index=False
)

print("\nValidation tuning results saved.")

# --------------------------------------------------
# STEP 7: CHECK SELECTED MODEL
# --------------------------------------------------

if best_model is None:
    raise RuntimeError(
        "No model satisfied the 5% validation FPR limit."
    )

print("\nBest Parameters:")
print(best_parameters)

print("Best Validation F1:", best_f1)
print("Selected Threshold:", best_threshold)

# --------------------------------------------------
# STEP 8: FINAL EVALUATION
# --------------------------------------------------

X_final_processed = imputer.transform(X_final)

final_scores = -best_model.score_samples(
    X_final_processed
)

final_predictions = (
    final_scores >= best_threshold
).astype(int)

accuracy = accuracy_score(y_final, final_predictions)
precision = precision_score(
    y_final, final_predictions, zero_division=0
)
recall = recall_score(
    y_final, final_predictions, zero_division=0
)
f1 = f1_score(
    y_final, final_predictions, zero_division=0
)

tn, fp, fn, tp = confusion_matrix(
    y_final, final_predictions, labels=[0, 1]
).ravel()

fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

roc_auc = roc_auc_score(y_final, final_scores)

print("\n========== FINAL EVALUATION ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print(f"FPR:       {fpr:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_final, final_predictions))

# --------------------------------------------------
# STEP 9: SAVE FINAL MODEL
# --------------------------------------------------

model_bundle = {
    "model": best_model,
    "imputer": imputer,
    "threshold": best_threshold,
    "parameters": best_parameters
}

joblib.dump(
    model_bundle,
    "models/isolation_forest_final.joblib"
)

# --------------------------------------------------
# STEP 10: SAVE FINAL METRICS
# --------------------------------------------------

final_metrics = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "false_positive_rate": fpr,
    "true_positives": tp,
    "true_negatives": tn,
    "false_positives": fp,
    "false_negatives": fn
}])

final_metrics.to_csv(
    "outputs/isolation_forest_final_metrics.csv",
    index=False
)

# Save final predictions
alerts = pd.DataFrame({
    "actual_label": y_final,
    "anomaly_score": final_scores,
    "predicted_label": final_predictions
})

alerts.to_csv(
    "outputs/isolation_forest_final_alerts.csv",
    index=False
)

print("\nFinal model and evaluation files saved successfully!")
print("\nIsolation Forest final tuning completed.")