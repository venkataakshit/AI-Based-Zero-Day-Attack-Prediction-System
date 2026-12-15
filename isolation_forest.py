import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)


# ==========================================
# 1. CREATE OUTPUT FOLDERS
# ==========================================

Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)


# ==========================================
# 2. LOAD PREPARED DATA
# ==========================================

print("\nLoading prepared dataset...")

data = joblib.load("outputs/prepared_data.joblib")

X_train = data["X_train"]
X_calibration = data["X_calibration"]
X_test = data["X_test"]

y_test = np.asarray(data["y_test"]).ravel()

print("Training:", X_train.shape)
print("Calibration:", X_calibration.shape)
print("Testing:", X_test.shape)


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

print("\nHandling missing values...")

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_calibration = imputer.transform(X_calibration)
X_test = imputer.transform(X_test)


# ==========================================
# 4. CREATE ISOLATION FOREST MODEL
# ==========================================

print("\nCreating Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination="auto",
    max_features=1.0,
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 5. TRAIN THE MODEL
# ==========================================

print("\nTraining Isolation Forest...")

model.fit(X_train)

print("Training completed successfully!")


# ==========================================
# 6. CALCULATE ANOMALY SCORES
# ==========================================

print("\nCalculating anomaly scores...")

# Higher score = more anomalous

train_scores = -model.score_samples(X_train)

calibration_scores = -model.score_samples(
    X_calibration
)

test_scores = -model.score_samples(
    X_test
)


# ==========================================
# 7. THRESHOLD COMPARISON
# ==========================================

print("\n====================================")
print("THRESHOLD COMPARISON")
print("====================================")

threshold_values = [0.99, 0.97, 0.95, 0.90, 0.85]

threshold_results = []

for q in threshold_values:

    temp_threshold = np.quantile(
        calibration_scores,
        q
    )

    temp_predictions = (
        test_scores > temp_threshold
    ).astype(int)

    temp_precision = precision_score(
        y_test,
        temp_predictions,
        zero_division=0
    )

    temp_recall = recall_score(
        y_test,
        temp_predictions,
        zero_division=0
    )

    temp_f1 = f1_score(
        y_test,
        temp_predictions,
        zero_division=0
    )

    temp_accuracy = accuracy_score(
        y_test,
        temp_predictions
    )

    temp_fpr = np.sum(
        (y_test == 0) & (temp_predictions == 1)
    ) / max(np.sum(y_test == 0), 1)

    threshold_results.append({

        "Percentile": q,

        "Threshold": temp_threshold,

        "Accuracy": temp_accuracy,

        "Precision": temp_precision,

        "Recall": temp_recall,

        "F1_Score": temp_f1,

        "False_Positive_Rate": temp_fpr

    })

    print(f"\nPercentile: {q}")
    print(f"Threshold: {temp_threshold:.6f}")
    print(f"Accuracy: {temp_accuracy:.4f}")
    print(f"Precision: {temp_precision:.4f}")
    print(f"Recall: {temp_recall:.4f}")
    print(f"F1 Score: {temp_f1:.4f}")
    print(f"FPR: {temp_fpr:.4f}")


# Save threshold comparison

pd.DataFrame(threshold_results).to_csv(
    "outputs/isolation_forest_threshold_comparison.csv",
    index=False
)


# ==========================================
# 8. SELECT FINAL THRESHOLD
# ==========================================

print("\nSelecting final threshold...")

# Final threshold based on 1% target
# false-positive rate on benign calibration data.

FALSE_POSITIVE_TARGET = 0.01

threshold = np.quantile(
    calibration_scores,
    1 - FALSE_POSITIVE_TARGET
)

print("Selected threshold:", threshold)


# ==========================================
# 9. TRAINING EVALUATION
# ==========================================

train_predictions = (
    train_scores > threshold
).astype(int)

training_false_positive_rate = np.mean(
    train_predictions == 1
)

calibration_predictions = (
    calibration_scores > threshold
).astype(int)

calibration_false_positive_rate = np.mean(
    calibration_predictions == 1
)

print("\nTraining Evaluation:")

print(
    "Training benign anomaly rate:",
    training_false_positive_rate
)

print(
    "Training normal recognition rate:",
    1 - training_false_positive_rate
)

print(
    "Calibration false positive rate:",
    calibration_false_positive_rate
)


# ==========================================
# 10. TEST THE MODEL
# ==========================================

print("\nTesting Isolation Forest...")

y_pred = (
    test_scores > threshold
).astype(int)


# ==========================================
# 11. PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

false_positive_rate = np.sum(
    (y_test == 0) & (y_pred == 1)
) / max(np.sum(y_test == 0), 1)

roc_auc = roc_auc_score(
    y_test,
    test_scores
)


# ==========================================
# 12. DISPLAY RESULTS
# ==========================================

print("\n====================================")
print("ISOLATION FOREST RESULTS")
print("====================================")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"False Positive Rate: {false_positive_rate:.4f}")


# ==========================================
# 13. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0
    )
)


# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["BENIGN", "ATTACK"]
)

display.plot(cmap="Blues")

plt.title("Isolation Forest Confusion Matrix")

plt.tight_layout()

plt.savefig(
    "outputs/isolation_forest_confusion_matrix.png"
)

plt.close()


# ==========================================
# 15. GENERATE THREAT SCORES
# ==========================================

minimum = test_scores.min()
maximum = test_scores.max()

if maximum > minimum:

    threat_score = (
        (test_scores - minimum)
        / (maximum - minimum)
    ) * 100

else:

    threat_score = np.zeros_like(test_scores)


# ==========================================
# 16. GENERATE SECURITY ALERTS
# ==========================================

alerts = pd.DataFrame({

    "Actual": y_test,

    "Predicted": y_pred,

    "Anomaly_Score": test_scores,

    "Threat_Score": threat_score,

    "Alert": np.where(
        y_pred == 1,
        "SUSPICIOUS ACTIVITY",
        "NORMAL TRAFFIC"
    )

})

alerts.to_csv(
    "outputs/isolation_forest_alerts.csv",
    index=False
)


# ==========================================
# 17. SAVE TRAINED MODEL
# ==========================================

joblib.dump(

    {

        "model": model,

        "imputer": imputer,

        "threshold": threshold,

        "feature_names": list(data["feature_names"])

    },

    "models/isolation_forest_model.joblib"

)


# ==========================================
# 18. SAVE PERFORMANCE METRICS
# ==========================================

results = {

    "Accuracy": float(accuracy),

    "Precision": float(precision),

    "Recall": float(recall),

    "F1_Score": float(f1),

    "ROC_AUC": float(roc_auc),

    "False_Positive_Rate": float(false_positive_rate),

    "Training_Normal_Recognition_Rate": float(
        1 - training_false_positive_rate
    ),

    "Calibration_False_Positive_Rate": float(
        calibration_false_positive_rate
    ),

    "Threshold": float(threshold)

}

pd.DataFrame([results]).to_csv(
    "outputs/isolation_forest_metrics.csv",
    index=False
)


# ==========================================
# 19. FINAL MESSAGE
# ==========================================

print("\n====================================")
print("ISOLATION FOREST COMPLETED")
print("====================================")

print("\nModel saved successfully.")
print("Metrics saved successfully.")
print("Threshold comparison saved successfully.")
print("Confusion matrix saved successfully.")
print("Security alerts generated successfully.")