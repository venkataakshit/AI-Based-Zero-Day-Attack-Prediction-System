import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

print("\nStarting Model Comparison...\n")

# --------------------------------------------------
# STEP 1: CREATE OUTPUT FOLDER
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

# --------------------------------------------------
# STEP 2: LOAD FINAL MODEL METRICS
# --------------------------------------------------

models = {
    "Isolation Forest": "outputs/isolation_forest_final_metrics.csv",
    "One-Class SVM": "outputs/one_class_svm_final_metrics.csv",
    "Autoencoder": "outputs/autoencoder_final_metrics.csv"
}

comparison_data = []

for model_name, file_path in models.items():

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Missing file: {file_path}"
        )

    df = pd.read_csv(file_path)

    row = df.iloc[0].to_dict()
    row["model"] = model_name

    comparison_data.append(row)

# Create comparison DataFrame
comparison_df = pd.DataFrame(comparison_data)

# Arrange columns
comparison_df = comparison_df[
    [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "false_positive_rate"
    ]
]

# --------------------------------------------------
# STEP 3: SAVE COMPARISON TABLE
# --------------------------------------------------

comparison_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

print("MODEL COMPARISON TABLE")
print("-----------------------------------------")

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "accuracy": "{:.4f}".format,
            "precision": "{:.4f}".format,
            "recall": "{:.4f}".format,
            "f1_score": "{:.4f}".format,
            "roc_auc": "{:.4f}".format,
            "false_positive_rate": "{:.4f}".format
        }
    )
)

# --------------------------------------------------
# STEP 4: IDENTIFY BEST MODEL
# --------------------------------------------------

best_model = comparison_df.loc[
    comparison_df["f1_score"].idxmax()
]

print("\nBEST MODEL")
print("-----------------------------------------")

print("Model:", best_model["model"])
print("F1 Score:", round(best_model["f1_score"], 4))
print("Accuracy:", round(best_model["accuracy"], 4))
print("Recall:", round(best_model["recall"], 4))
print("ROC-AUC:", round(best_model["roc_auc"], 4))

# --------------------------------------------------
# STEP 5: GENERATE PERFORMANCE COMPARISON GRAPH
# --------------------------------------------------

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]

plot_data = comparison_df.set_index("model")[metrics]

ax = plot_data.plot(
    kind="bar",
    figsize=(12, 6),
    width=0.8
)

ax.set_title("Performance Comparison of Anomaly Detection Models")
ax.set_xlabel("Machine Learning Models")
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.legend(title="Performance Metrics")
ax.grid(axis="y", linestyle="--", alpha=0.5)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "outputs/model_performance_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 6: GENERATE F1 SCORE COMPARISON
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    comparison_df["model"],
    comparison_df["f1_score"]
)

plt.title("F1 Score Comparison")
plt.xlabel("Models")
plt.ylabel("F1 Score")
plt.ylim(0, 1.05)
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "outputs/f1_score_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 7: GENERATE FALSE POSITIVE RATE GRAPH
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    comparison_df["model"],
    comparison_df["false_positive_rate"]
)

plt.title("False Positive Rate Comparison")
plt.xlabel("Models")
plt.ylabel("False Positive Rate")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig(
    "outputs/false_positive_rate_comparison.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# STEP 8: GENERATE CONFUSION MATRICES
# --------------------------------------------------

alert_files = {
    "Isolation Forest": "outputs/isolation_forest_final_alerts.csv",
    "One-Class SVM": "outputs/one_class_svm_final_alerts.csv",
    "Autoencoder": "outputs/autoencoder_final_alerts.csv"
}

for model_name, file_path in alert_files.items():

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Missing alert file: {file_path}"
        )

    alerts = pd.read_csv(file_path)

    actual = alerts["actual_label"]
    predicted = alerts["predicted_label"]

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Attack"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        f"outputs/{safe_name}_confusion_matrix_final.png",
        dpi=300
    )

    plt.close()

# --------------------------------------------------
# STEP 9: SAVE BEST MODEL INFORMATION
# --------------------------------------------------

best_model_info = pd.DataFrame([{
    "best_model": best_model["model"],
    "accuracy": best_model["accuracy"],
    "precision": best_model["precision"],
    "recall": best_model["recall"],
    "f1_score": best_model["f1_score"],
    "roc_auc": best_model["roc_auc"],
    "false_positive_rate": best_model["false_positive_rate"]
}])

best_model_info.to_csv(
    "outputs/best_model_summary.csv",
    index=False
)

# --------------------------------------------------
# STEP 10: COMPLETION
# --------------------------------------------------

print("\nCOMPARISON COMPLETED SUCCESSFULLY!")

print("\nGenerated Files:")
print("1. model_comparison.csv")
print("2. best_model_summary.csv")
print("3. model_performance_comparison.png")
print("4. f1_score_comparison.png")
print("5. false_positive_rate_comparison.png")
print("6. Three final confusion matrix images")

print("\nCheck the outputs folder.")