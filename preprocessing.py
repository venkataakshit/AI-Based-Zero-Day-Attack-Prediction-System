import pandas as pd
import numpy as np
from pathlib import Path
import json

# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA_PATH = Path("data/MachineLearningCVE")
OUTPUT_PATH = Path("outputs")

OUTPUT_PATH.mkdir(exist_ok=True)

MAX_ROWS_PER_CLASS = 5000


# ==========================================
# 2. LOAD ALL DATASET FILES
# ==========================================

def load_dataset():

    print("\nLoading CICIDS2017 Dataset...")

    files = list(DATA_PATH.glob("*.csv"))

    if not files:
        raise FileNotFoundError(
            "No CSV files found inside data/MachineLearningCVE"
        )

    print("Number of CSV files:", len(files))

    samples = {}

    for file in files:

        print("\nReading:", file.name)

        for chunk in pd.read_csv(
            file,
            chunksize=100000,
            low_memory=False,
            encoding="utf-8",
            encoding_errors="replace",
            on_bad_lines="skip"
        ):

            # Clean column names
            chunk.columns = chunk.columns.str.strip()

            # Identify label column
            label_col = next(
                (c for c in chunk.columns if c.lower() == "label"),
                None
            )

            if label_col is None:
                raise ValueError("Label column not found")

            # Clean labels
            chunk[label_col] = (
                chunk[label_col]
                .astype(str)
                .str.strip()
            )

            # Remove unwanted columns
            unwanted = [
                "Flow ID",
                "Source IP",
                "Destination IP",
                "Timestamp"
            ]

            chunk.drop(
                columns=[
                    c for c in unwanted if c in chunk.columns
                ],
                inplace=True
            )

            # Convert features into numeric values
            feature_cols = [
                c for c in chunk.columns if c != label_col
            ]

            for col in feature_cols:
                chunk[col] = pd.to_numeric(
                    chunk[col],
                    errors="coerce"
                )

            # Replace infinity
            chunk.replace(
                [np.inf, -np.inf],
                np.nan,
                inplace=True
            )

            # Collect balanced samples per class
            for label, group in chunk.groupby(label_col):

                group = group.drop(columns=[label_col])

                if label not in samples:
                    samples[label] = group

                else:
                    samples[label] = pd.concat(
                        [samples[label], group],
                        ignore_index=True
                    )

                if len(samples[label]) > MAX_ROWS_PER_CLASS:

                    samples[label] = samples[label].sample(
                        n=MAX_ROWS_PER_CLASS,
                        random_state=42
                    )

        print("Completed:", file.name)

    X_list = []
    y_list = []

    for label, frame in samples.items():

        X_list.append(frame)

        y_list.extend([label] * len(frame))

    X = pd.concat(X_list, ignore_index=True)

    y = pd.Series(y_list, name="Label")

    return X, y


# ==========================================
# 3. DATA INSPECTION
# ==========================================

def inspect_data(X, y):

    print("\n========== DATASET INFORMATION ==========")

    print("\nDataset Shape:", X.shape)

    print("\nFeature Information:")

    print(X.info())

    print("\nMissing Values:")

    print(X.isnull().sum().sum())

    print("\nDuplicate Records:")

    print(X.duplicated().sum())

    print("\nClass Distribution:")

    print(y.value_counts())


# ==========================================
# 4. DATA CLEANING
# ==========================================

def clean_data(X, y):

    print("\n========== DATA CLEANING ==========")

    # Remove completely empty columns
    X = X.dropna(axis=1, how="all")

    # Remove constant features
    constant_cols = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]

    X.drop(columns=constant_cols, inplace=True)

    # Remove duplicate rows
    combined = X.copy()
    combined["Label"] = y.values

    combined.drop_duplicates(inplace=True)

    y = combined["Label"]

    X = combined.drop(columns=["Label"])

    # Replace infinite values
    X.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    print("Remaining Features:", X.shape[1])

    print("Remaining Records:", X.shape[0])

    print("Missing Values:", X.isnull().sum().sum())

    return X, y


# ==========================================
# 5. LABEL PREPARATION
# ==========================================

def prepare_labels(y):

    print("\n========== LABEL PREPARATION ==========")

    y_binary = (
        y.str.upper() != "BENIGN"
    ).astype(int)

    print("\nLabel Mapping:")

    print("0 = BENIGN")
    print("1 = ATTACK / ANOMALY")

    print("\nBinary Class Distribution:")

    print(y_binary.value_counts())

    return y_binary


# ==========================================
# 6. SAVE PROCESSED DATA
# ==========================================

def save_data(X, y, y_binary):

    print("\n========== SAVING DATA ==========")

    processed = X.copy()

    processed["Original_Label"] = y.values

    processed["Binary_Label"] = y_binary.values

    output_file = OUTPUT_PATH / "processed_dataset.csv"

    processed.to_csv(output_file, index=False)

    # Save feature names for consistent model inputs later
    with open(
        OUTPUT_PATH / "feature_names.json",
        "w"
    ) as f:

        json.dump(list(X.columns), f, indent=4)

    print("Processed dataset saved:", output_file)


# ==========================================
# 7. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    X, y = load_dataset()

    inspect_data(X, y)

    X, y = clean_data(X, y)

    y_binary = prepare_labels(y)

    save_data(X, y, y_binary)

    print("\n====================================")
    print("DATA PREPROCESSING COMPLETED")
    print("====================================")