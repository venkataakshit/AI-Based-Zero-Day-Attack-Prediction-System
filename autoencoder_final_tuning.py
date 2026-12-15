import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from itertools import product
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("\nStarting Autoencoder Final Tuning...\n")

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
# STEP 4: DEFINE AUTOENCODER BUILDER
# --------------------------------------------------

def build_autoencoder(
    input_dim,
    hidden_size,
    bottleneck_size,
    dropout_rate,
    learning_rate
):

    inputs = Input(shape=(input_dim,))

    # Encoder
    x = Dense(hidden_size, activation="relu")(inputs)
    x = Dropout(dropout_rate)(x)

    encoded = Dense(
        bottleneck_size,
        activation="relu"
    )(x)

    # Decoder
    x = Dense(hidden_size, activation="relu")(encoded)

    outputs = Dense(
        input_dim,
        activation="linear"
    )(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mse"
    )

    return model


# --------------------------------------------------
# STEP 5: DEFINE HYPERPARAMETERS
# --------------------------------------------------

hidden_sizes = [32, 48, 64]
bottleneck_sizes = [8, 12]
dropout_rates = [0.1, 0.2]
learning_rates = [0.001, 0.0005]

combinations = list(product(
    hidden_sizes,
    bottleneck_sizes,
    dropout_rates,
    learning_rates
))

print("\nTotal combinations:", len(combinations))

# --------------------------------------------------
# STEP 6: TRAIN AND VALIDATE MODELS
# --------------------------------------------------

results = []

best_f1 = -1
best_model = None
best_threshold = None
best_parameters = None

for hidden_size, bottleneck_size, dropout_rate, learning_rate in combinations:

    print(
        f"\nTesting: hidden={hidden_size}, "
        f"bottleneck={bottleneck_size}, "
        f"dropout={dropout_rate}, "
        f"learning_rate={learning_rate}"
    )

    tf.keras.backend.clear_session()
    tf.random.set_seed(42)

    model = build_autoencoder(
        input_dim=X_train_scaled.shape[1],
        hidden_size=hidden_size,
        bottleneck_size=bottleneck_size,
        dropout_rate=dropout_rate,
        learning_rate=learning_rate
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    history = model.fit(
        X_train_scaled,
        X_train_scaled,
        epochs=100,
        batch_size=256,
        validation_split=0.15,
        callbacks=[early_stopping],
        verbose=0
    )

    # Calibration reconstruction errors
    calibration_reconstruction = model.predict(
        X_calibration_scaled,
        verbose=0
    )

    calibration_errors = np.mean(
        np.square(
            X_calibration_scaled - calibration_reconstruction
        ),
        axis=1
    )

    # Threshold for approximately 5% calibration FPR
    threshold = np.percentile(calibration_errors, 95)

    # Validation reconstruction errors
    validation_scaled = scaler.transform(
        imputer.transform(X_validation)
    )

    validation_reconstruction = model.predict(
        validation_scaled,
        verbose=0
    )

    validation_errors = np.mean(
        np.square(
            validation_scaled - validation_reconstruction
        ),
        axis=1
    )

    y_pred = (validation_errors >= threshold).astype(int)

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
        "hidden_size": hidden_size,
        "bottleneck_size": bottleneck_size,
        "dropout_rate": dropout_rate,
        "learning_rate": learning_rate,
        "threshold": threshold,
        "epochs_trained": len(history.history["loss"]),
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

    # Select best model with validation FPR <= 5%
    if fpr <= 0.05 and f1 > best_f1:

        best_f1 = f1
        best_model = model
        best_threshold = threshold

        best_parameters = {
            "hidden_size": hidden_size,
            "bottleneck_size": bottleneck_size,
            "dropout_rate": dropout_rate,
            "learning_rate": learning_rate
        }

# --------------------------------------------------
# STEP 7: SAVE TUNING RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="f1_score",
    ascending=False
)

results_df.to_csv(
    "outputs/autoencoder_final_tuning_results.csv",
    index=False
)

print("\nTuning results saved.")

# --------------------------------------------------
# STEP 8: CHECK BEST MODEL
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
# STEP 9: FINAL EVALUATION
# --------------------------------------------------

X_final_imputed = imputer.transform(X_final)
X_final_scaled = scaler.transform(X_final_imputed)

final_reconstruction = best_model.predict(
    X_final_scaled,
    verbose=0
)

final_errors = np.mean(
    np.square(
        X_final_scaled - final_reconstruction
    ),
    axis=1
)

final_predictions = (
    final_errors >= best_threshold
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

roc_auc = roc_auc_score(y_final, final_errors)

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
# STEP 10: SAVE FINAL MODEL
# --------------------------------------------------

best_model.save(
    "models/autoencoder_final.keras"
)

preprocessing_bundle = {
    "imputer": imputer,
    "scaler": scaler,
    "threshold": best_threshold,
    "parameters": best_parameters
}

joblib.dump(
    preprocessing_bundle,
    "models/autoencoder_final_preprocessing.joblib"
)

# --------------------------------------------------
# STEP 11: SAVE FINAL METRICS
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
    "outputs/autoencoder_final_metrics.csv",
    index=False
)

# Save final predictions
alerts = pd.DataFrame({
    "actual_label": y_final,
    "anomaly_score": final_errors,
    "predicted_label": final_predictions
})

alerts.to_csv(
    "outputs/autoencoder_final_alerts.csv",
    index=False
)

print("\nFinal model and evaluation files saved successfully!")
print("\nAutoencoder final tuning completed.")