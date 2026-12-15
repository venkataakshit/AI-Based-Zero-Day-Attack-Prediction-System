
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

st.set_page_config(
    page_title="One-Class SVM Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ One-Class SVM - Attack Detection Dashboard")
st.write("AI-Based Zero-Day Attack Prediction System")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("models/one_class_svm_final.joblib")

try:
    bundle = load_model()
    model = bundle["model"]
    imputer = bundle["imputer"]
    scaler = bundle["scaler"]
    threshold = bundle["threshold"]
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Model metrics
metrics_path = "outputs/one_class_svm_final_metrics.csv"

try:
    metrics = pd.read_csv(metrics_path).iloc[0]

    st.subheader("Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    col2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    col3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    col4.metric("F1 Score", f"{metrics['f1'] * 100:.2f}%")

    col5, col6 = st.columns(2)
    col5.metric("ROC-AUC", f"{metrics['roc_auc'] * 100:.2f}%")
    col6.metric("False Positive Rate", f"{metrics['fpr'] * 100:.2f}%")

except Exception as e:
    st.warning(f"Metrics could not be loaded: {e}")

st.divider()

# CSV upload
st.subheader("Upload Network Traffic Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file containing network traffic features",
    type=["csv"]
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.write("Uploaded Dataset Preview")
    st.dataframe(data.head())

    if st.button("Detect Attacks"):
        try:
            # Match training features
            feature_names = bundle["feature_names"]
            missing = [f for f in feature_names if f not in data.columns]

            if missing:
                st.error(
                    f"Missing {len(missing)} required features. "
                    "Please upload a dataset with the model's expected features."
                )
                st.stop()

            X = data[feature_names].apply(pd.to_numeric, errors="coerce")
            X = imputer.transform(X)
            X = scaler.transform(X)

            scores = -model.decision_function(X)
            predictions = (scores > threshold).astype(int)

            results = data.copy()
            results["Anomaly Score"] = scores
            results["Prediction"] = [
                "Attack" if p == 1 else "Benign"
                for p in predictions
            ]

            st.subheader("Detection Results")

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Records", len(results))
            c2.metric("Attacks Detected", int(predictions.sum()))
            c3.metric("Benign Records", int((predictions == 0).sum()))

            st.dataframe(results)

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Detection Report",
                csv,
                "one_class_svm_detection_report.csv",
                "text/csv"
            )

        except Exception as e:
            st.error(f"Detection failed: {e}")

st.divider()
st.caption("One-Class SVM | AI-Based Zero-Day Attack Prediction System")
