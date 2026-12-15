import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split

# ==========================================
# 1. LOAD PROCESSED DATASET
# ==========================================

print("\nLoading processed dataset...")

data = pd.read_csv(
    "outputs/processed_dataset.csv"
)

print("Dataset shape:", data.shape)


# ==========================================
# 2. SEPARATE FEATURES AND LABELS
# ==========================================

X = data.drop(
    columns=["Original_Label", "Binary_Label"]
)

original_labels = data["Original_Label"]

y = data["Binary_Label"].astype(int)

# Ensure numeric values
X = X.apply(pd.to_numeric, errors="coerce")

X.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)

print("\nTotal features:", X.shape[1])


# ==========================================
# 3. SEPARATE BENIGN AND ATTACK DATA
# ==========================================

benign_indices = np.where(y == 0)[0]

attack_indices = np.where(y == 1)[0]

print("\nBENIGN records:", len(benign_indices))

print("ATTACK records:", len(attack_indices))


# ==========================================
# 4. SPLIT BENIGN DATA
# ==========================================

benign_train, benign_remaining = train_test_split(
    benign_indices,
    train_size=0.70,
    random_state=42
)

benign_calibration, benign_test = train_test_split(
    benign_remaining,
    test_size=0.50,
    random_state=42
)


# ==========================================
# 5. PREPARE TRAINING DATA
# ==========================================

X_train = X.iloc[benign_train].copy()

print("\nTraining records:", len(X_train))

print("Training contains BENIGN traffic only.")


# ==========================================
# 6. PREPARE CALIBRATION DATA
# ==========================================

X_calibration = X.iloc[benign_calibration].copy()

print(
    "Calibration records:",
    len(X_calibration)
)


# ==========================================
# 7. PREPARE TESTING DATA
# ==========================================

test_indices = np.concatenate([
    benign_test,
    attack_indices
])

np.random.seed(42)

np.random.shuffle(test_indices)

X_test = X.iloc[test_indices].copy()

y_test = y.iloc[test_indices].copy()

original_test_labels = (
    original_labels.iloc[test_indices].copy()
)

print("\nTesting records:", len(X_test))

print("\nTesting distribution:")

print(y_test.value_counts())


# ==========================================
# 8. SAVE PREPARED DATA
# ==========================================

prepared_data = {

    "X_train": X_train,

    "X_calibration": X_calibration,

    "X_test": X_test,

    "y_test": y_test,

    "original_test_labels": original_test_labels,

    "feature_names": list(X.columns)

}

joblib.dump(
    prepared_data,
    "outputs/prepared_data.joblib"
)


# ==========================================
# 9. FINAL INFORMATION
# ==========================================

print("\n====================================")

print("DATA PREPARATION COMPLETED")

print("====================================")

print("Training:", len(X_train))

print("Calibration:", len(X_calibration))

print("Testing:", len(X_test))

print("\nPrepared data saved successfully.")