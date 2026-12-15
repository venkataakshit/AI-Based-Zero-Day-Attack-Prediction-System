import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI-Based Zero-Day Attack Prediction",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI-Based Zero-Day Attack Prediction System")

st.markdown(
    "Machine Learning-Based Network Traffic Anomaly Detection"
)

st.divider()

# --------------------------------------------------
# LOAD FEATURE NAMES
# --------------------------------------------------

@st.cache_data
def load_feature_names():

    with open("outputs/feature_names.json", "r") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ["features", "feature_names", "columns"]:
            if key in data:
                return data[key]

    raise ValueError("Could not identify feature names in JSON file.")


# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    isolation_forest = joblib.load(
        "models/isolation_forest_final.joblib"
    )

    one_class_svm = joblib.load(
        "models/one_class_svm_final.joblib"
    )

    autoencoder = tf.keras.models.load_model(
        "models/autoencoder_final.keras"
    )

    autoencoder_preprocessing = joblib.load(
        "models/autoencoder_final_preprocessing.joblib"
    )

    return (
        isolation_forest,
        one_class_svm,
        autoencoder,
        autoencoder_preprocessing
    )


# --------------------------------------------------
# LOAD MODEL COMPARISON
# --------------------------------------------------

@st.cache_data
def load_comparison():

    return pd.read_csv(
        "outputs/model_comparison.csv"
    )


# --------------------------------------------------
# LOAD ALL REQUIRED FILES
# --------------------------------------------------

try:

    feature_names = load_feature_names()

    (
        isolation_forest,
        one_class_svm,
        autoencoder,
        autoencoder_preprocessing
    ) = load_models()

    comparison = load_comparison()

except Exception as error:

    st.error(f"Unable to load project files: {error}")

    st.info(
        "Check whether the trained models and output files "
        "exist in their correct folders."
    )

    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Home",
        "Attack Detection",
        "Model Comparison",
        "About Project"
    ]
)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.header("Dashboard Overview")

    st.write(
        "This system uses unsupervised machine learning "
        "to identify unusual network traffic patterns."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Detection Models", "3")

    col2.metric("Input Features", len(feature_names))

    col3.metric("Best Model", "Autoencoder")

    st.divider()

    st.subheader("Available Detection Algorithms")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("Isolation Forest")
        st.write("Detects unusual data points using isolation.")

    with col2:
        st.info("One-Class SVM")
        st.write("Identifies data points outside the learned normal region.")

    with col3:
        st.info("Autoencoder")
        st.write("Detects anomalies using reconstruction error.")

    st.subheader("Best Model Performance")

    best = comparison.loc[
        comparison["f1_score"].idxmax()
    ]

    a, b, c, d = st.columns(4)

    a.metric("Accuracy", f"{best['accuracy'] * 100:.2f}%")
    b.metric("Precision", f"{best['precision'] * 100:.2f}%")
    c.metric("Recall", f"{best['recall'] * 100:.2f}%")
    d.metric("F1 Score", f"{best['f1_score'] * 100:.2f}%")


# --------------------------------------------------
# ATTACK DETECTION PAGE
# --------------------------------------------------

elif page == "Attack Detection":

    st.header("Network Traffic Attack Detection")

    st.write(
        "Upload a network traffic CSV containing the required "
        "numerical CICIDS2017 features."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"]
    )

    model_choice = st.selectbox(
        "Select Detection Model",
        [
            "Autoencoder",
            "Isolation Forest",
            "One-Class SVM"
        ]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.success("Dataset uploaded successfully!")

            st.subheader("Uploaded Dataset")

            st.write("Dataset shape:", df.shape)

            st.dataframe(df.head())

            # Clean column names
            df.columns = df.columns.astype(str).str.strip()

            # Remove label column if present
            label_columns = [
                col for col in df.columns
                if col.strip().lower() in ["label", "class", "target"]
            ]

            input_df = df.drop(
                columns=label_columns,
                errors="ignore"
            ).copy()

            # Match uploaded columns to training features
            normalized_columns = {
                str(col).strip().lower(): col
                for col in input_df.columns
            }

            matched_df = pd.DataFrame(index=input_df.index)

            missing_features = []

            for feature in feature_names:

                original_column = normalized_columns.get(
                    str(feature).strip().lower()
                )

                if original_column is not None:
                    matched_df[feature] = pd.to_numeric(
                        input_df[original_column],
                        errors="coerce"
                    )
                else:
                    matched_df[feature] = np.nan
                    missing_features.append(feature)

            if missing_features:

                st.warning(
                    f"{len(missing_features)} required features "
                    "were missing and will be imputed. "
                    "Predictions may be unreliable."
                )

            # Replace infinite values with NaN
            matched_df = matched_df.replace(
                [np.inf, -np.inf],
                np.nan
            )

            st.write(
                f"Features prepared: {matched_df.shape[1]}"
            )

            if st.button("Start Attack Detection"):

                with st.spinner("Analyzing network traffic..."):

                    # --------------------------------------
                    # AUTOENCODER
                    # --------------------------------------

                    if model_choice == "Autoencoder":

                        imputer = autoencoder_preprocessing["imputer"]
                        scaler = autoencoder_preprocessing["scaler"]
                        threshold = autoencoder_preprocessing["threshold"]

                        processed = imputer.transform(matched_df)

                        processed = scaler.transform(processed)

                        reconstruction = autoencoder.predict(
                            processed,
                            verbose=0
                        )

                        scores = np.mean(
                            np.square(processed - reconstruction),
                            axis=1
                        )

                        predictions = (
                            scores >= threshold
                        ).astype(int)

                    # --------------------------------------
                    # ISOLATION FOREST
                    # --------------------------------------

                    elif model_choice == "Isolation Forest":

                        imputer = isolation_forest["imputer"]
                        model = isolation_forest["model"]
                        threshold = isolation_forest["threshold"]

                        processed = imputer.transform(matched_df)

                        scores = -model.score_samples(processed)

                        predictions = (
                            scores >= threshold
                        ).astype(int)

                    # --------------------------------------
                    # ONE-CLASS SVM
                    # --------------------------------------

                    else:

                        imputer = one_class_svm["imputer"]
                        scaler = one_class_svm["scaler"]
                        model = one_class_svm["model"]
                        threshold = one_class_svm["threshold"]

                        processed = imputer.transform(matched_df)

                        processed = scaler.transform(processed)

                        scores = -model.decision_function(
                            processed
                        ).ravel()

                        predictions = (
                            scores >= threshold
                        ).astype(int)

                    # --------------------------------------
                    # GENERATE RESULTS
                    # --------------------------------------

                    results = df.copy()

                    results["Anomaly_Score"] = scores

                    results["Prediction"] = np.where(
                        predictions == 1,
                        "Suspicious / Anomaly",
                        "Normal"
                    )

                    st.session_state["prediction_results"] = results

                    st.session_state["prediction_model"] = model_choice

                st.success("Attack detection completed!")

            # --------------------------------------
            # DISPLAY RESULTS
            # --------------------------------------

            if "prediction_results" in st.session_state:

                if st.session_state.get("prediction_model") == model_choice:

                    results = st.session_state["prediction_results"]

                    total = len(results)

                    attacks = (
                        results["Prediction"] ==
                        "Suspicious / Anomaly"
                    ).sum()

                    normal = total - attacks

                    st.divider()

                    st.subheader("Detection Summary")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Records", total)

                    col2.metric("Suspicious Records", int(attacks))

                    col3.metric("Normal Records", int(normal))

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results.head(100),
                        use_container_width=True
                    )

                    # Download report
                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="Download Prediction Report",
                        data=csv,
                        file_name="attack_detection_results.csv",
                        mime="text/csv"
                    )

                    # Visualize predictions
                    st.subheader("Traffic Classification")

                    chart_data = pd.DataFrame({
                        "Category": ["Normal", "Suspicious"],
                        "Count": [normal, attacks]
                    })

                    st.bar_chart(
                        chart_data.set_index("Category")
                    )

        except Exception as error:

            st.error(f"Error processing dataset: {error}")

            st.info(
                "Check the CSV format and ensure it contains "
                "the expected network traffic features."
            )


# --------------------------------------------------
# MODEL COMPARISON PAGE
# --------------------------------------------------

elif page == "Model Comparison":

    st.header("Machine Learning Model Comparison")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.subheader("Performance Metrics")

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    chart_data = comparison.set_index("model")[metrics]

    st.bar_chart(chart_data)

    st.subheader("False Positive Rate")

    fpr_data = comparison.set_index("model")[
        ["false_positive_rate"]
    ]

    st.bar_chart(fpr_data)

    st.subheader("Generated Performance Graphs")

    graph_files = [
        "outputs/model_performance_comparison.png",
        "outputs/f1_score_comparison.png",
        "outputs/false_positive_rate_comparison.png"
    ]

    for graph in graph_files:

        if Path(graph).exists():

            st.image(
                graph,
                use_container_width=True
            )


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.header("About the Project")

    st.markdown("""
    ### AI-Based Zero-Day Attack Prediction System

    **Objective:**

    To identify unusual network traffic patterns using
    unsupervised machine learning algorithms.

    **Dataset:**

    CICIDS2017

    **Algorithms Used:**

    1. Isolation Forest
    2. One-Class SVM
    3. Autoencoder

    **Technologies:**

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - TensorFlow / Keras
    - Streamlit

    **Current Best Model:**

    Autoencoder

    The system identifies anomalies based on patterns learned
    from benign network traffic. An anomaly alert does not
    automatically establish that an attack or zero-day exploit
    has occurred.
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-Based Zero-Day Attack Prediction System | "
    "Academic Project"
)