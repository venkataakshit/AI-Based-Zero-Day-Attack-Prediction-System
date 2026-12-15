
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ==========================================
# 1. CREATE OUTPUT FOLDER
# ==========================================

Path("outputs").mkdir(exist_ok=True)

print("\n====================================")
print("MODEL OPTIMIZATION STARTED")
print("====================================")


# ==========================================
# 2. CONFIGURATION
# ==========================================

MAX_FALSE_POSITIVE_RATE = 0.05

RANDOM_STATE = 42

VALIDATION_SIZE = 0.50


# ==========================================
# 3. LOAD MODEL ALERT FILES
# ==========================================

model_files = {

    "Isolation Forest": {
        "file": "outputs/isolation_forest_alerts.csv",
        "score_column": "Anomaly_Score"
    },

    "One-Class SVM": {
        "file": "outputs/one_class_svm_alerts.csv",
        "score_column": "Anomaly_Score"
    },

    "Autoencoder": {
        "file": "outputs/autoencoder_alerts.csv",
        "score_column": "Reconstruction_Error"
    }

}


# ==========================================
# 4. OPTIMIZATION FUNCTION
# ==========================================

def optimize_model(
    model_name,
    file_path,
    score_column
):

    print("\n====================================")
    print("OPTIMIZING:", model_name)
    print("====================================")

    # Load alerts

    data = pd.read_csv(file_path)

    y = data["Actual"].to_numpy()

    scores = data[score_column].to_numpy()

    # Check data

    if not np.isfinite(scores).all():

        raise ValueError(
            f"Invalid scores found in {model_name}"
        )

    # Split validation and final evaluation

    indices = np.arange(len(y))

    validation_indices, test_indices = train_test_split(

        indices,

        test_size=VALIDATION_SIZE,

        random_state=RANDOM_STATE,

        stratify=y

    )

    y_validation = y[validation_indices]

    validation_scores = scores[validation_indices]

    y_test = y[test_indices]

    test_scores = scores[test_indices]


    # ======================================
    # 5. SELECT OPTIMAL THRESHOLD
    # ======================================

    print("\nSearching for optimal threshold...")

    candidate_thresholds = np.unique(

        np.quantile(

            validation_scores,

            np.linspace(0.50, 0.999, 200)

        )

    )

    best_threshold = None

    best_f1 = -1

    best_validation_fpr = None

    best_validation_recall = None

    for threshold in candidate_thresholds:

        predictions = (
            validation_scores > threshold
        ).astype(int)

        precision = precision_score(
            y_validation,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_validation,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_validation,
            predictions,
            zero_division=0
        )

        false_positives = np.sum(
            (y_validation == 0) &
            (predictions == 1)
        )

        benign_count = np.sum(
            y_validation == 0
        )

        fpr = false_positives / max(
            benign_count,
            1
        )

        # Select the highest F1 score
        # subject to the FPR constraint.

        if fpr <= MAX_FALSE_POSITIVE_RATE:

            if f1 > best_f1:

                best_f1 = f1

                best_threshold = threshold

                best_validation_fpr = fpr

                best_validation_recall = recall


    # ======================================
    # 6. HANDLE NO VALID THRESHOLD
    # ======================================

    if best_threshold is None:

        raise RuntimeError(
            f"No valid threshold found for {model_name}"
        )


    print("\nSelected threshold:", best_threshold)

    print(
        "Validation F1:",
        round(best_f1, 4)
    )

    print(
        "Validation Recall:",
        round(best_validation_recall, 4)
    )

    print(
        "Validation FPR:",
        round(best_validation_fpr, 4)
    )


    # ======================================
    # 7. FINAL EVALUATION
    # ======================================

    print("\nEvaluating on untouched final subset...")

    final_predictions = (
        test_scores > best_threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_test,
        final_predictions
    )

    precision = precision_score(
        y_test,
        final_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        final_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        final_predictions,
        zero_division=0
    )

    false_positives = np.sum(
        (y_test == 0) &
        (final_predictions == 1)
    )

    benign_count = np.sum(
        y_test == 0
    )

    fpr = false_positives / max(
        benign_count,
        1
    )

    roc_auc = roc_auc_score(
        y_test,
        test_scores
    )

    cm = confusion_matrix(
        y_test,
        final_predictions,
        labels=[0, 1]
    )


    # ======================================
    # 8. DISPLAY RESULTS
    # ======================================

    print("\nFINAL RESULTS")

    print("Accuracy:", round(accuracy, 4))

    print("Precision:", round(precision, 4))

    print("Recall:", round(recall, 4))

    print("F1 Score:", round(f1, 4))

    print("ROC-AUC:", round(roc_auc, 4))

    print("False Positive Rate:", round(fpr, 4))

    print("\nConfusion Matrix:")

    print(cm)


    # ======================================
    # 9. RETURN RESULTS
    # ======================================

    return {

        "Model": model_name,

        "Threshold": float(best_threshold),

        "Validation_F1": float(best_f1),

        "Validation_Recall": float(
            best_validation_recall
        ),

        "Validation_FPR": float(
            best_validation_fpr
        ),

        "Accuracy": float(accuracy),

        "Precision": float(precision),

        "Recall": float(recall),

        "F1_Score": float(f1),

        "ROC_AUC": float(roc_auc),

        "False_Positive_Rate": float(fpr),

        "True_Negatives": int(cm[0, 0]),

        "False_Positives": int(cm[0, 1]),

        "False_Negatives": int(cm[1, 0]),

        "True_Positives": int(cm[1, 1])

    }


# ==========================================
# 10. RUN OPTIMIZATION
# ==========================================

all_results = []

for model_name, config in model_files.items():

    result = optimize_model(

        model_name,

        config["file"],

        config["score_column"]

    )

    all_results.append(result)


# ==========================================
# 11. CREATE COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(

    "outputs/optimized_model_comparison.csv",

    index=False

)


# ==========================================
# 12. DISPLAY FINAL COMPARISON
# ==========================================

print("\n====================================")

print("OPTIMIZED MODEL COMPARISON")

print("====================================")

print(

    results_df[
        [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1_Score",
            "ROC_AUC",
            "False_Positive_Rate"
        ]
    ].to_string(index=False)

)


# ==========================================
# 13. IDENTIFY BEST MODEL
# ==========================================

best_model = results_df.loc[
    results_df["F1_Score"].idxmax()
]

print("\n====================================")

print("BEST MODEL")

print("====================================")

print("Model:", best_model["Model"])

print("F1 Score:", best_model["F1_Score"])

print("Accuracy:", best_model["Accuracy"])

print("Recall:", best_model["Recall"])

print("Precision:", best_model["Precision"])

print("ROC-AUC:", best_model["ROC_AUC"])


print("\n====================================")

print("MODEL OPTIMIZATION COMPLETED")

print("====================================")

print(
    "\nResults saved to:",
    "outputs/optimized_model_comparison.csv"
)
