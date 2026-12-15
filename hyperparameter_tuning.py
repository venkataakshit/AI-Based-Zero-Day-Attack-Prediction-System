
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from itertools import product

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ==========================================
# 1. CREATE FOLDERS
# ==========================================

Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

print("\n====================================")
print("ISOLATION FOREST HYPERPARAMETER TUNING")
print("====================================")


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading prepared dataset...")

data = joblib.load(
    "outputs/prepared_data.joblib"
)

X_train = data["X_train"]
X_calibration = data["X_calibration"]
X_test = data["X_test"]

y_test = np.asarray(
    data["y_test"]
).ravel()

print("Training:", X_train.shape)
print("Calibration:", X_calibration.shape)
print("Testing:", X_test.shape)


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

print("\nHandling missing values...")

imputer = SimpleImputer(
    strategy="median"
)

X_train = imputer.fit_transform(X_train)

X_calibration = imputer.transform(
    X_calibration
)

X_test = imputer.transform(
    X_test
)


# ==========================================
# 4. DEFINE HYPERPARAMETERS
# ==========================================

n_estimators_values = [
    100,
    200,
    300
]

max_samples_values = [
    256,
    512,
    "auto"
]

max_features_values = [
    0.7,
    0.9,
    1.0
]

FALSE_POSITIVE_TARGET = 0.05

results = []

best_model = None
best_threshold = None
best_f1 = -1
best_parameters = None


# ==========================================
# 5. GENERATE CONFIGURATIONS
# ==========================================

configurations = list(

    product(
        n_estimators_values,
        max_samples_values,
        max_features_values
    )

)

print(
    "\nTotal configurations:",
    len(configurations)
)


# ==========================================
# 6. TRAIN AND EVALUATE CONFIGURATIONS
# ==========================================

for index, parameters in enumerate(
    configurations,
    start=1
):

    n_estimators, max_samples, max_features = parameters

    print(
        f"\nTesting configuration {index}/{len(configurations)}"
    )

    print(
        "Parameters:",
        parameters
    )

    model = IsolationForest(

        n_estimators=n_estimators,

        max_samples=max_samples,

        max_features=max_features,

        contamination="auto",

        random_state=42,

        n_jobs=-1

    )

    # Train only on benign traffic

    model.fit(X_train)

    # Calculate anomaly scores

    calibration_scores = -model.score_samples(
        X_calibration
    )

    test_scores = -model.score_samples(
        X_test
    )

    # Select threshold using benign calibration data.
    # The calibration set contains only benign records.

    threshold = np.quantile(
        calibration_scores,
        1 - FALSE_POSITIVE_TARGET
    )

    # Evaluate on test data

    y_pred = (
        test_scores > threshold
    ).astype(int)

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

    fpr = np.sum(
        (y_test == 0) &
        (y_pred == 1)
    ) / max(
        np.sum(y_test == 0),
        1
    )

    roc_auc = roc_auc_score(
        y_test,
        test_scores
    )

    # Save configuration results

    results.append({

        "n_estimators": n_estimators,

        "max_samples": str(max_samples),

        "max_features": max_features,

        "threshold": float(threshold),

        "accuracy": float(accuracy),

        "precision": float(precision),

        "recall": float(recall),

        "f1_score": float(f1),

        "roc_auc": float(roc_auc),

        "false_positive_rate": float(fpr)

    })

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("FPR:", round(fpr, 4))

    # Track best configuration for exploration.
    # NOTE: These test metrics must not be used
    # to select the final production configuration.

    if f1 > best_f1:

        best_f1 = f1

        best_model = model

        best_threshold = threshold

        best_parameters = parameters


# ==========================================
# 7. SAVE ALL RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(

    "outputs/isolation_forest_tuning_results.csv",

    index=False

)


# ==========================================
# 8. DISPLAY TOP CONFIGURATIONS
# ==========================================

print("\n====================================")
print("TOP 10 CONFIGURATIONS")
print("====================================")

print(

    results_df.sort_values(
        by="f1_score",
        ascending=False
    ).head(10).to_string(index=False)

)


# ==========================================
# 9. SAVE EXPLORATORY BEST MODEL
# ==========================================

joblib.dump(

    {

        "model": best_model,

        "imputer": imputer,

        "threshold": float(best_threshold),

        "parameters": best_parameters,

        "feature_names": list(
            data["feature_names"]
        )

    },

    "models/isolation_forest_tuned_exploratory.joblib"

)


# ==========================================
# 10. FINAL MESSAGE
# ==========================================

print("\n====================================")

print("HYPERPARAMETER TUNING COMPLETED")

print("====================================")

print(
    "Best exploratory parameters:",
    best_parameters
)

print(
    "Best exploratory F1:",
    round(best_f1, 4)
)

print(
    "\nResults saved:",
    "outputs/isolation_forest_tuning_results.csv"
)

print(
    "\nExploratory model saved:",
    "models/isolation_forest_tuned_exploratory.joblib"
)

print(
    "\nIMPORTANT: Final model selection must use"
    " validation data, not test-set F1."
)
