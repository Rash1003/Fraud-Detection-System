import pandas as pd
import streamlit as st
import joblib

REQUIRED_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

@st.cache_resource
def load_models():

    random_forest = joblib.load(
        "models/random_forest.joblib"
    )

    gradient_boosting = joblib.load(
        "models/gradient_boosting.joblib"
    )

    isolation_forest = joblib.load(
        "models/isolation_forest.joblib"
    )

    return random_forest, gradient_boosting, isolation_forest
try:
    rf_model, gb_model, if_model = load_models()
    st.sidebar.success("All ML models loaded successfully!")

except Exception as e:
    st.sidebar.error(f"Model loading failed: {e}")


st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🔍",
    layout="wide"
)

# Application title
st.title("Intelligent Financial Fraud Detection System")

st.markdown(
    "An AI-powered application for analysing financial "
    "transactions and identifying potentially fraudulent patterns."
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Dashboard",
        "Upload Transactions",
        "Run Detection",
        "Fraud Analysis",
        "Model Performance",
        "About Project"
    ]
)

# Dashboard page

if page == "Dashboard":

    st.header("Dashboard Overview")

    if "results" in st.session_state:

        results = st.session_state["results"]

        total = len(results)

        fraud_detected = (
            results["Random_Forest_Prediction"] == 1
        ).sum()

        anomalies_detected = (
            results["Isolation_Forest_Prediction"] == 1
        ).sum()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Transactions", total)

        with col2:
            st.metric("RF Fraud Predictions", fraud_detected)

        with col3:
            st.metric("IF Anomalies Detected", anomalies_detected)

        st.success("Transaction analysis is completed.")

    elif "uploaded_df" in st.session_state:

        total = len(st.session_state["uploaded_df"])

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Transactions", total)

        with col2:
            st.metric("RF Fraud Predictions", "Pending")

        with col3:
            st.metric("IF Anomalies Detected", "Pending")

        st.info("Run fraud detection to view predictions.")

    else:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Transactions", 0)

        with col2:
            st.metric("RF Fraud Predictions", 0)

        with col3:
            st.metric("IF Anomalies Detected", 0)

        st.info("Upload a transaction dataset to begin analysis.")


# Upload page
elif page == "Upload Transactions":

    st.header("Upload Transaction Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    # Process a newly uploaded file
    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file)

            missing_columns = [
                col for col in REQUIRED_COLUMNS
                if col not in df.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif df[REQUIRED_COLUMNS].isnull().any().any():
                st.error("Dataset contains missing values.")

            elif not df[REQUIRED_COLUMNS].apply(
                pd.to_numeric, errors="coerce"
            ).notnull().all().all():
                st.error("Required columns must contain numeric values.")

            else:
                st.session_state["uploaded_df"] = df
                st.success("Dataset uploaded and validated successfully!")

        except Exception as e:
            st.error(f"Error reading CSV file: {e}")

    # Display previously uploaded dataset
    if "uploaded_df" in st.session_state:

        df = st.session_state["uploaded_df"]

        st.subheader("Dataset Overview")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Total Transactions", len(df))

        with col2:
            st.metric("Total Columns", len(df.columns))

        st.subheader("Transaction Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        st.success("Your dataset is ready for analysis.")

    else:
        st.info("Please upload a CSV file to begin.")


# Run Detection page
elif page == "Run Detection":

    st.header("Run Fraud Detection")

    if "uploaded_df" not in st.session_state:

        st.warning("Please upload a transaction dataset first.")

    else:

        df = st.session_state["uploaded_df"]

        st.write("Dataset is ready for analysis.")
        st.write("Total Transactions:", len(df))

        if st.button("Run Fraud Detection"):

            with st.spinner("Analysing transactions..."):

                X_new = df[REQUIRED_COLUMNS].copy()

                # Random Forest predictions
                rf_predictions = rf_model.predict(X_new)

                # Gradient Boosting predictions
                gb_predictions = gb_model.predict(X_new)

                # Isolation Forest predictions
                if_predictions = if_model.predict(X_new)

                # Convert Isolation Forest labels
                if_predictions = (
                    if_predictions == -1
                ).astype(int)

                # Store results
                results = df.copy()

                results["Random_Forest_Prediction"] = rf_predictions
                results["Gradient_Boosting_Prediction"] = gb_predictions
                results["Isolation_Forest_Prediction"] = if_predictions

                st.session_state["results"] = results

            st.success("Transaction analysis completed successfully!")

            st.subheader("Prediction Preview")

            st.dataframe(
                results.head(10),
                use_container_width=True
            )


# Fraud analysis page
elif page == "Fraud Analysis":

    st.header("Fraud Analysis")

    if "results" not in st.session_state:
        st.warning("Please run fraud detection first.")

    else:
        results = st.session_state["results"]

        total = len(results)

        rf_fraud = (results["Random_Forest_Prediction"] == 1).sum()
        gb_fraud = (results["Gradient_Boosting_Prediction"] == 1).sum()
        if_anomalies = (results["Isolation_Forest_Prediction"] == 1).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Transactions", total)
        col2.metric("Random Forest Predictions", rf_fraud)
        col3.metric("Gradient Boosting Predictions", gb_fraud)
        col4.metric("Isolation Forest Anomalies", if_anomalies)

        st.divider()

        st.subheader("Model Prediction Comparison")

        prediction_counts = pd.DataFrame({
            "Model": [
                "Random Forest",
                "Gradient Boosting",
                "Isolation Forest"
            ],
            "Flagged Transactions": [
                rf_fraud,
                gb_fraud,
                if_anomalies
            ]
        })

        st.bar_chart(prediction_counts.set_index("Model"))

        st.subheader("Transaction Prediction Results")
        st.subheader("Filter Transactions")

        filter_option = st.selectbox(
        "Choose which transactions to view:",
        [
            "All Transactions",
            "Random Forest - Potential Fraud",
            "Gradient Boosting - Potential Fraud",
            "Isolation Forest - Anomalies",
            "Flagged by At Least Two Models"
        ]
)   
        

        display_results = results.copy()

        display_results["Random Forest Result"] = (
            display_results["Random_Forest_Prediction"]
            .map({0: "Likely Legitimate", 1: "Potential Fraud"})
        )

        display_results["Gradient Boosting Result"] = (
            display_results["Gradient_Boosting_Prediction"]
            .map({0: "Likely Legitimate", 1: "Potential Fraud"})
        )

        display_results["Isolation Forest Result"] = (
            display_results["Isolation_Forest_Prediction"]
            .map({0: "Normal", 1: "Anomaly"})
        )

        if filter_option == "Random Forest - Potential Fraud":
         display_results = display_results[
        display_results["Random_Forest_Prediction"] == 1
    ]

        elif filter_option == "Gradient Boosting - Potential Fraud":
            display_results = display_results[
                display_results["Gradient_Boosting_Prediction"] == 1
            ]

        elif filter_option == "Isolation Forest - Anomalies":
            display_results = display_results[
                display_results["Isolation_Forest_Prediction"] == 1
            ]

        elif filter_option == "Flagged by At Least Two Models":
        
                display_results = display_results[
                    (
                        display_results["Random_Forest_Prediction"]
                        + display_results["Gradient_Boosting_Prediction"]
                        + display_results["Isolation_Forest_Prediction"]
                    ) >= 2
                ]

        st.write("Transactions displayed:", len(display_results))
        st.dataframe(
            display_results,
            use_container_width=True
        )
        csv_data = display_results.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered Results",
            data=csv_data,
            file_name="fraud_analysis_results.csv",
            mime="text/csv"
        )


# Model performance page
elif page == "Model Performance":

    st.header("Model Performance")
    st.subheader("Test-Set Performance")

    performance = pd.DataFrame({
        "Model": [
            "Random Forest",
            "Gradient Boosting",
            "Isolation Forest"
        ],
        "Accuracy": [0.9995, 0.9982, 0.9607],
        "Precision": [0.9710, 0.4783, 0.0328],
        "Recall": [0.7053, 0.8105, 0.7895],
        "F1-Score": [0.8171, 0.6016, 0.0630]
    })

    st.dataframe(
        performance.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Precision, Recall and F1-Score")

    chart_data = performance.set_index("Model")[
        ["Precision", "Recall", "F1-Score"]
    ]

    st.bar_chart(chart_data)


# About page
elif page == "About Project":

    st.header("About the Project")

    st.write("""
    This project uses three machine learning algorithms:

    1. Random Forest
    2. Gradient Boosting
    3. Isolation Forest

    SHAP is used to explain predictions made by the Random Forest model.
    """)
