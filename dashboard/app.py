
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Telecom Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# 2. PROJECT PATHS
# --------------------------------------------------

# app.py is inside dashboard.
# parent.parent points to the project root.

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "final_churn_model.joblib"

# --------------------------------------------------
# 3. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model(model_path):
    bundle = joblib.load(model_path)
    return bundle


if not MODEL_PATH.exists():
    st.error("Model file not found!")
    st.write("Expected model location:")
    st.code(str(MODEL_PATH))
    st.info(
        "Please ensure final_churn_model.joblib "
        "is inside the project's models folder."
    )
    st.stop()

try:
    model_bundle = load_model(str(MODEL_PATH))

    model = model_bundle["model"]
    threshold = float(model_bundle["threshold"])
    model_name = model_bundle.get(
        "model_name", "Trained Churn Model"
    )

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# --------------------------------------------------
# 4. APPLICATION HEADER
# --------------------------------------------------

st.title("📊 Telecom Customer Churn Prediction")

st.markdown(
    """
    Predict customer churn using a trained Machine Learning model.

    Enter customer information to estimate the probability
    that the customer will discontinue the telecom service.
    """
)

st.divider()

# --------------------------------------------------
# 5. MODEL INFORMATION
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Model", model_name)

with col2:
    st.metric("Decision Threshold", f"{threshold:.2f}")

with col3:
    st.metric("Input Features", "19")

st.divider()

# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

st.sidebar.title("About the Project")

st.sidebar.markdown(
    """
    **Telecom Customer Churn Analysis**

    This application uses a tuned Random Forest
    model to predict customer churn.

    **Machine Learning Workflow**
    - Data preprocessing
    - Exploratory data analysis
    - Feature encoding and scaling
    - Model training
    - Hyperparameter tuning
    - Threshold optimization
    - Customer churn prediction
    """
)

st.sidebar.markdown("---")

st.sidebar.subheader("Prediction Threshold")
st.sidebar.write(f"Current threshold: **{threshold:.2f}**")

st.sidebar.caption(
    "The model predicts churn when the estimated "
    "probability is greater than or equal to this threshold."
)

# --------------------------------------------------
# 7. CUSTOMER INPUT FORM
# --------------------------------------------------

st.header("👤 Customer Information")

with st.form("customer_prediction_form"):

    st.subheader("Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

    with col2:
        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

    with col3:
        partner = st.selectbox(
            "Has Partner?",
            ["Yes", "No"]
        )

    col1, col2 = st.columns(2)

    with col1:
        dependents = st.selectbox(
            "Has Dependents?",
            ["Yes", "No"]
        )

    with col2:
        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12,
            step=1
        )

    st.divider()

    st.subheader("Telecom Services")

    col1, col2, col3 = st.columns(3)

    with col1:
        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

    with col2:
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

    with col3:
        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

    col1, col2 = st.columns(2)

    with col1:
        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

    col1, col2 = st.columns(2)

    with col1:
        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

    col1, col2 = st.columns(2)

    with col1:
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

    with col2:
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    st.subheader("Billing and Contract Information")

    col1, col2 = st.columns(2)

    with col1:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

    with col2:
        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    col1, col2 = st.columns(2)

    with col1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0
        )

    with col2:
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=100000.0,
            value=float(tenure * monthly_charges),
            step=10.0
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------------------------
# 8. PREDICTION
# --------------------------------------------------

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    customer_df = pd.DataFrame([customer_data])

    try:
        churn_probability = float(
            model.predict_proba(customer_df)[0, 1]
        )

        predicted_churn = int(
            churn_probability >= threshold
        )

        # Risk category
        if churn_probability >= 0.60:
            risk_category = "High Risk"
        elif churn_probability >= threshold:
            risk_category = "Medium Risk"
        else:
            risk_category = "Low Risk"

        prediction_label = (
            "Churn" if predicted_churn == 1 else "No Churn"
        )

        st.divider()

        # --------------------------------------------------
        # 9. DISPLAY RESULTS
        # --------------------------------------------------

        st.header("📈 Prediction Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Churn Probability",
                f"{churn_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Prediction",
                prediction_label
            )

        with col3:
            st.metric(
                "Risk Category",
                risk_category
            )

        # --------------------------------------------------
        # 10. PROBABILITY GAUGE
        # --------------------------------------------------

        st.subheader("Churn Probability Gauge")

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=churn_probability * 100,
                number={"suffix": "%"},
                title={"text": "Churn Probability"},
                gauge={
                    "axis": {
                        "range": [0, 100]
                    },
                    "bar": {
                        "color": "#2563EB"
                    },
                    "steps": [
                        {
                            "range": [0, threshold * 100],
                            "color": "#DCFCE7"
                        },
                        {
                            "range": [
                                threshold * 100,
                                60
                            ],
                            "color": "#FEF3C7"
                        },
                        {
                            "range": [60, 100],
                            "color": "#FEE2E2"
                        }
                    ],
                    "threshold": {
                        "line": {
                            "color": "black",
                            "width": 4
                        },
                        "thickness": 0.75,
                        "value": threshold * 100
                    }
                }
            )
        )

        fig.update_layout(
            height=350,
            margin=dict(l=30, r=30, t=60, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # --------------------------------------------------
        # 11. BUSINESS INTERPRETATION
        # --------------------------------------------------

        st.subheader("💡 Customer Retention Recommendations")

        if risk_category == "High Risk":

            st.error(
                "High churn risk detected. "
                "Consider prioritizing this customer "
                "for retention outreach."
            )

            st.markdown(
                """
                Recommended actions:
                - Contact the customer proactively.
                - Review pricing and available offers.
                - Understand service-related complaints.
                - Consider suitable loyalty benefits.
                """
            )

        elif risk_category == "Medium Risk":

            st.warning(
                "The customer has a moderate churn risk. "
                "Consider preventive retention measures."
            )

            st.markdown(
                """
                Recommended actions:
                - Monitor customer engagement.
                - Review contract and billing preferences.
                - Offer relevant service improvements.
                - Collect customer feedback.
                """
            )

        else:

            st.success(
                "The customer is currently classified "
                "as low churn risk by the model."
            )

            st.markdown(
                """
                Recommended actions:
                - Maintain service quality.
                - Continue regular customer engagement.
                - Monitor changes in customer behavior.
                """
            )

        # --------------------------------------------------
        # 12. CUSTOMER DETAILS
        # --------------------------------------------------

        st.divider()

        st.subheader("Customer Input Summary")

        st.dataframe(
            customer_df.T.rename(
                columns={0: "Customer Value"}
            ),
            use_container_width=True
        )

        # --------------------------------------------------
        # 13. DOWNLOAD PREDICTION
        # --------------------------------------------------

        result_data = customer_data.copy()

        result_data.update({
            "Churn_Probability": round(
                churn_probability, 4
            ),
            "Predicted_Churn": predicted_churn,
            "Prediction_Label": prediction_label,
            "Risk_Category": risk_category,
            "Decision_Threshold": threshold
        })

        result_df = pd.DataFrame([result_data])

        csv_data = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Report",
            data=csv_data,
            file_name="customer_churn_prediction.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# 14. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Telecom Customer Churn Analysis & Predictive Modeling | "
    "Machine Learning Project"
)

st.caption(
    "Note: Predictions are model estimates, not guarantees "
    "of actual customer behavior."
)


# --------------------------------------------------
# 15. BATCH CUSTOMER CHURN PREDICTION
# --------------------------------------------------

st.divider()

st.header("📂 Batch Customer Churn Prediction")

st.write(
    "Upload a CSV file containing multiple customer records "
    "to predict churn for all customers."
)

# Expected model input columns
required_columns = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

# Downloadable sample template
template_df = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0
}])

st.download_button(
    label="⬇️ Download CSV Template",
    data=template_df.to_csv(index=False).encode("utf-8"),
    file_name="churn_prediction_template.csv",
    mime="text/csv"
)

uploaded_file = st.file_uploader(
    "Upload Customer CSV",
    type=["csv"],
    key="batch_csv"
)

if uploaded_file is not None:

    try:
        batch_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data Preview")
        st.dataframe(batch_df.head(), use_container_width=True)

        missing_columns = [
            col for col in required_columns
            if col not in batch_df.columns
        ]

        if missing_columns:
            st.error(
                f"Missing required columns: {missing_columns}"
            )

        elif batch_df.empty:
            st.error("The uploaded CSV contains no customer records.")

        elif batch_df[required_columns].isnull().any().any():
            st.error(
                "Missing values found in required input columns. "
                "Please clean the CSV and upload it again."
            )

        else:
            if st.button(
                "🚀 Predict Churn for All Customers",
                key="batch_predict"
            ):

                # Keep only the 19 required model features
                batch_input = batch_df[required_columns].copy()

                # Predict probabilities
                probabilities = model.predict_proba(
                    batch_input
                )[:, 1]

                # Apply selected threshold
                predictions = (
                    probabilities >= threshold
                ).astype(int)

                # Add predictions
                results_df = batch_df.copy()

                results_df["Churn_Probability"] = probabilities
                results_df["Predicted_Churn"] = predictions

                results_df["Prediction_Label"] = [
                    "Churn" if p == 1 else "No Churn"
                    for p in predictions
                ]

                results_df["Risk_Category"] = [
                    "High Risk" if p >= 0.60
                    else "Medium Risk" if p >= threshold
                    else "Low Risk"
                    for p in probabilities
                ]

                st.success(
                    f"Successfully predicted "
                    f"{len(results_df)} customers!"
                )

                # Summary metrics
                total_customers = len(results_df)
                predicted_churners = int(predictions.sum())
                predicted_non_churners = (
                    total_customers - predicted_churners
                )

                churn_rate = (
                    predicted_churners / total_customers
                ) * 100

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Total Customers",
                    total_customers
                )

                col2.metric(
                    "Predicted Churn",
                    predicted_churners
                )

                col3.metric(
                    "Predicted No Churn",
                    predicted_non_churners
                )

                col4.metric(
                    "Predicted Churn Rate",
                    f"{churn_rate:.2f}%"
                )

                # Risk category distribution
                st.subheader("Risk Category Distribution")

                risk_counts = (
                    results_df["Risk_Category"]
                    .value_counts()
                    .reindex(
                        ["Low Risk", "Medium Risk", "High Risk"],
                        fill_value=0
                    )
                )

                st.bar_chart(risk_counts)

                # Prediction results
                st.subheader("Customer Prediction Results")

                st.dataframe(
                    results_df,
                    use_container_width=True
                )

                # Download complete results
                csv_results = results_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Batch Prediction Results",
                    data=csv_results,
                    file_name="batch_churn_predictions.csv",
                    mime="text/csv",
                    key="batch_download"
                )

    except Exception as e:
        st.error(f"Unable to process CSV: {e}")
