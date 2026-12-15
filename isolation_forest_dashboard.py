
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Page configuration
st.set_page_config(
    page_title="Isolation Forest Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Isolation Forest - Attack Detection")
st.subheader("AI-Based Zero-Day Attack Prediction System")

st.write(
    "Anomaly detection using the Isolation Forest machine learning algorithm."
)

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("models/isolation_forest_final.joblib")

@st.cache_data
def load_features():
    with open("outputs/feature_names.json", "r") as file:
        features = json.load(file)

    if isinstance(features, dict):
        features = features.get("feature_names", features.get("features"))

    return features

try:
    bundle = load_model()
    feature_names = load_features()

    model = bundle["model"]
    imputer = bundle["imputer"]
    threshold = bundle["threshold"]

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# Model performance
st.divider()
st.header("📊 Model Performance")

try:
    metrics = pd.read_csv(
        "outputs/isolation_forest_final_metrics.csv"
    ).iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    col2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    col3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1 Score", f"{metrics['f1'] * 100:.2f}%")
    col5.metric("ROC-AUC", f"{metrics['roc_auc'] * 100:.2f}%")
    col6.metric("False Positive Rate", f"{metrics['fpr'] * 100:.2f}%")

except Exception as e:
    st.warning(f"Unable to load metrics: {e}")

# Confusion matrix from saved alerts
st.divider()
st.header("📈 Confusion Matrix")

try:
    alerts = pd.read_csv(
        "outputs/isolation_forest_final_alerts.csv"
    )

    if {"Actual", "Prediction"}.issubset(alerts.columns):
        cm = confusion_matrix(
            alerts["Actual"],
            alerts["Prediction"]
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Benign", "Attack"]
        )

        display.plot(ax=ax, cmap="Blues", values_format="d")
        ax.set_title("Isolation Forest Confusion Matrix")

        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Actual and Prediction columns were not found in alerts.")

except Exception as e:
    st.warning(f"Confusion matrix unavailable: {e}")

# Attack detection
st.divider()
st.header("🔍 Network Traffic Attack Detection")

st.write(
    "Upload a CSV file containing the same network traffic features "
    "used during model training."
)

uploaded_file = st.file_uploader(
    "Upload network traffic CSV",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")
    st.dataframe(data.head())

    if st.button("🚀 Detect Attacks"):

        try:
            missing_features = [
                feature for feature in feature_names
                if feature not in data.columns
            ]

            if missing_features:
                st.error(
                    f"Missing {len(missing_features)} required features. "
                    "Upload a CSV containing all expected model features."
                )
                st.stop()

            X = data[feature_names].apply(
                pd.to_numeric,
                errors="coerce"
            )

            X = imputer.transform(X)

            anomaly_scores = -model.score_samples(X)

            predictions = (
                anomaly_scores > threshold
            ).astype(int)

            results = data.copy()

            results["Anomaly Score"] = anomaly_scores

            results["Prediction"] = np.where(
                predictions == 1,
                "Attack",
                "Benign"
            )

            st.subheader("Detection Summary")

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Records", len(results))
            c2.metric("Attacks Detected", int(predictions.sum()))
            c3.metric(
                "Benign Records",
                int((predictions == 0).sum())
            )

            st.subheader("Prediction Results")
            st.dataframe(results)

            report = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download Detection Report",
                data=report,
                file_name="isolation_forest_detection_report.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Detection error: {e}")

st.divider()

st.caption(
    "Isolation Forest | AI-Based Zero-Day Attack Prediction System"
)
