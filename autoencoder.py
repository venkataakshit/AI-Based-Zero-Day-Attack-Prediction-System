
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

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
# 1. REPRODUCIBILITY AND FOLDERS
# ==========================================

np.random.seed(42)
tf.random.set_seed(42)

Path("outputs").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

print("\nStarting Autoencoder...")


# ==========================================
# 2. LOAD PREPARED DATA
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
# 4. FEATURE SCALING
# ==========================================

print("\nScaling features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(
    X_train
)

X_calibration = scaler.transform(
    X_calibration
)

X_test = scaler.transform(
    X_test
)

input_dimension = X_train.shape[1]


# ==========================================
# 5. BUILD AUTOENCODER
# ==========================================

print("\nBuilding Autoencoder Neural Network...")

input_layer = Input(
    shape=(input_dimension,)
)

# Encoder

encoded = Dense(
    48,
    activation="relu"
)(input_layer)

encoded = Dropout(
    0.1
)(encoded)

encoded = Dense(
    24,
    activation="relu"
)(encoded)

# Bottleneck

bottleneck = Dense(
    12,
    activation="relu"
)(encoded)

# Decoder

decoded = Dense(
    24,
    activation="relu"
)(bottleneck)

decoded = Dense(
    48,
    activation="relu"
)(decoded)

output_layer = Dense(
    input_dimension,
    activation="linear"
)(decoded)


autoencoder = Model(
    inputs=input_layer,
    outputs=output_layer
)


# ==========================================
# 6. COMPILE MODEL
# ==========================================

autoencoder.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="mse",

    metrics=["mae"]

)

autoencoder.summary()


# ==========================================
# 7. TRAIN AUTOENCODER
# ==========================================

print("\nTraining Autoencoder...")

early_stopping = EarlyStopping(

    monitor="val_loss",

    patience=8,

    restore_best_weights=True

)

history = autoencoder.fit(

    X_train,

    X_train,

    epochs=100,

    batch_size=256,

    validation_split=0.15,

    shuffle=True,

    callbacks=[early_stopping],

    verbose=1

)

print("\nAutoencoder training completed!")


# ==========================================
# 8. CALCULATE RECONSTRUCTION ERRORS
# ==========================================

print("\nCalculating reconstruction errors...")


def calculate_reconstruction_error(
    original_data
):

    reconstructed_data = autoencoder.predict(
        original_data,
        verbose=0
    )

    errors = np.mean(

        np.square(
            original_data - reconstructed_data
        ),

        axis=1

    )

    return errors


train_errors = calculate_reconstruction_error(
    X_train
)

calibration_errors = calculate_reconstruction_error(
    X_calibration
)

test_errors = calculate_reconstruction_error(
    X_test
)


# ==========================================
# 9. THRESHOLD COMPARISON
# ==========================================

print("\n====================================")
print("THRESHOLD COMPARISON")
print("====================================")

threshold_values = [
    0.99,
    0.97,
    0.95,
    0.90,
    0.85
]

threshold_results = []

for q in threshold_values:

    temp_threshold = np.quantile(
        calibration_errors,
        q
    )

    temp_predictions = (
        test_errors > temp_threshold
    ).astype(int)

    temp_accuracy = accuracy_score(
        y_test,
        temp_predictions
    )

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

    temp_fpr = np.sum(
        (y_test == 0) &
        (temp_predictions == 1)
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

pd.DataFrame(
    threshold_results
).to_csv(
    "outputs/autoencoder_threshold_comparison.csv",
    index=False
)


# ==========================================
# 10. SELECT FINAL THRESHOLD
# ==========================================

print("\nSelecting final threshold...")

FALSE_POSITIVE_TARGET = 0.01

threshold = np.quantile(
    calibration_errors,
    1 - FALSE_POSITIVE_TARGET
)

print(
    "Selected threshold:",
    threshold
)


# ==========================================
# 11. TRAINING EVALUATION
# ==========================================

train_predictions = (
    train_errors > threshold
).astype(int)

training_anomaly_rate = np.mean(
    train_predictions == 1
)

calibration_predictions = (
    calibration_errors > threshold
).astype(int)

calibration_false_positive_rate = np.mean(
    calibration_predictions == 1
)

print("\nTraining Evaluation:")

print(
    "Training anomaly rate:",
    training_anomaly_rate
)

print(
    "Training normal recognition rate:",
    1 - training_anomaly_rate
)

print(
    "Calibration false positive rate:",
    calibration_false_positive_rate
)


# ==========================================
# 12. TEST MODEL
# ==========================================

print("\nTesting Autoencoder...")

y_pred = (
    test_errors > threshold
).astype(int)


# ==========================================
# 13. PERFORMANCE METRICS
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
    (y_test == 0) &
    (y_pred == 1)
) / max(np.sum(y_test == 0), 1)

roc_auc = roc_auc_score(
    y_test,
    test_errors
)


# ==========================================
# 14. DISPLAY RESULTS
# ==========================================

print("\n====================================")
print("AUTOENCODER RESULTS")
print("====================================")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"ROC-AUC: {roc_auc:.4f}")
print(f"False Positive Rate: {false_positive_rate:.4f}")


# ==========================================
# 15. CLASSIFICATION REPORT
# ==========================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=[
            "BENIGN",
            "ATTACK"
        ],
        zero_division=0
    )
)


# ==========================================
# 16. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "BENIGN",
        "ATTACK"
    ]
)

display.plot(cmap="Blues")

plt.title(
    "Autoencoder Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "outputs/autoencoder_confusion_matrix.png"
)

plt.close()


# ==========================================
# 17. THREAT SCORE
# ==========================================

minimum = test_errors.min()
maximum = test_errors.max()

if maximum > minimum:

    threat_score = (
        (test_errors - minimum)
        / (maximum - minimum)
    ) * 100

else:

    threat_score = np.zeros_like(
        test_errors
    )


# ==========================================
# 18. SECURITY ALERT GENERATION
# ==========================================

alerts = pd.DataFrame({

    "Actual": y_test,

    "Predicted": y_pred,

    "Reconstruction_Error": test_errors,

    "Threat_Score": threat_score,

    "Alert": np.where(
        y_pred == 1,
        "SUSPICIOUS ACTIVITY",
        "NORMAL TRAFFIC"
    )

})

alerts.to_csv(
    "outputs/autoencoder_alerts.csv",
    index=False
)


# ==========================================
# 19. SAVE TRAINING HISTORY
# ==========================================

pd.DataFrame(
    history.history
).to_csv(
    "outputs/autoencoder_training_history.csv",
    index=False
)


# ==========================================
# 20. SAVE MODEL
# ==========================================

autoencoder.save(
    "models/autoencoder_model.keras"
)

joblib.dump(

    {

        "imputer": imputer,

        "scaler": scaler,

        "threshold": threshold,

        "feature_names": list(
            data["feature_names"]
        )

    },

    "models/autoencoder_preprocessing.joblib"

)


# ==========================================
# 21. SAVE METRICS
# ==========================================

results = {

    "Accuracy": float(accuracy),

    "Precision": float(precision),

    "Recall": float(recall),

    "F1_Score": float(f1),

    "ROC_AUC": float(roc_auc),

    "False_Positive_Rate": float(
        false_positive_rate
    ),

    "Training_Normal_Recognition_Rate": float(
        1 - training_anomaly_rate
    ),

    "Calibration_False_Positive_Rate": float(
        calibration_false_positive_rate
    ),

    "Threshold": float(threshold)

}

pd.DataFrame(
    [results]
).to_csv(
    "outputs/autoencoder_metrics.csv",
    index=False
)


# ==========================================
# 22. COMPLETION
# ==========================================

print("\n====================================")
print("AUTOENCODER COMPLETED")
print("====================================")

print("\nAutoencoder model saved.")
print("Preprocessing objects saved.")
print("Metrics saved.")
print("Threshold comparison saved.")
print("Confusion matrix saved.")
print("Security alerts generated.")
