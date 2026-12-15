import joblib
import numpy as np
import pandas as pd

from itertools import product
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

print("\nStarting One-Class SVM Final Tuning...\n")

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
# STEP 3: PREPROCESS DATA
# --------------------------------------------------

imputer = SimpleImputer(strategy="median")

X_train_imputed = imputer.fit_transform(X_train)
X_calibration_imputed = imputer.transform(X_calibration)
X_validation_imputed = imputer.transform(X_validation)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_calibration_scaled = scaler.transform(X_calibration_imputed)
X_validation_scaled = scaler.transform(X_validation_imputed)

# --------------------------------------------------
# STEP 4: DEFINE HYPERPARAMETERS
# --------------------------------------------------

nu_values = [0.01, 0.03, 0.05]
gamma_values = ["scale", "auto", 0.01, 0.001]

combinations = list(product(nu_values, gamma_values))

print("\nTotal combinations:", len(combinations))

# --------------------------------------------------
# STEP 5: TRAIN AND VALIDATE MODELS
# --------------------------------------------------

results = []

best_f1 = -1
best_model = None
best_threshold = None
best_parameters = None

for nu, gamma in combinations:

    print(f"\nTesting: nu={nu}, gamma={gamma}")

    model = OneClassSVM(
        kernel="rbf",
        nu=nu,
        gamma=gamma
    )

    model.fit(X_train_scaled)

    # Calculate anomaly scores on benign calibration data
    calibration_scores = -model.decision_function(
        X_calibration_scaled
    ).ravel()

    # Threshold for approximately 5% calibration FPR
    threshold = np.percentile(calibration_scores, 95)

    # Validation anomaly scores
    validation_scores = -model.decision_function(
        scaler.transform(imputer.transform(X_validation))
    ).ravel()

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
        "nu": nu,
        "gamma": gamma,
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

    # Select best model under 5% validation FPR
    if fpr <= 0.05 and f1 > best_f1:

        best_f1 = f1
        best_model = model
        best_threshold = threshold

        best_parameters = {
            "kernel": "rbf",
            "nu": nu,
            "gamma": gamma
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
    "outputs/one_class_svm_final_tuning_results.csv",
    index=False
)

print("\nTuning results saved.")

# --------------------------------------------------
# STEP 7: CHECK BEST MODEL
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

X_final_imputed = imputer.transform(X_final)
X_final_scaled = scaler.transform(X_final_imputed)

final_scores = -best_model.decision_function(
    X_final_scaled
).ravel()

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
    "scaler": scaler,
    "threshold": best_threshold,
    "parameters": best_parameters
}

joblib.dump(
    model_bundle,
    "models/one_class_svm_final.joblib"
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
    "outputs/one_class_svm_final_metrics.csv",
    index=False
)

# Save final predictions
alerts = pd.DataFrame({
    "actual_label": y_final,
    "anomaly_score": final_scores,
    "predicted_label": final_predictions
})

alerts.to_csv(
    "outputs/one_class_svm_final_alerts.csv",
    index=False
)

print("\nFinal model and evaluation files saved successfully!")
print("\nOne-Class SVM final tuning completed.")