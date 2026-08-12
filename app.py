"""
app.py
------
Streamlit dashboard: "AI Customer Churn Prediction & Retention Strategy"

This file NEVER trains or fits anything. It only loads the artifacts that
src/train.py already saved (models/churn_dnn.keras, models/preprocessor.joblib)
and uses src/pipeline.py for predictions + retention recommendations.

Run from the project root:
    streamlit run app.py
"""

import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

# src/ modules use plain imports (e.g. "from predict import ..."), so we add
# src/ to the path here rather than turning this into a package import.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from predict import load_artifacts, REQUIRED_COLUMNS  # noqa: E402
from pipeline import run_pipeline, run_batch_pipeline  # noqa: E402

OUTPUTS_DIR = "outputs"

METRICS = {
    "Accuracy": 0.7701,
    "Precision": 0.5511,
    "Recall": 0.7295,
    "F1 Score": 0.6279,
    "ROC-AUC": 0.8406,
}

RISK_COLORS = {"LOW": "#2ecc71", "MEDIUM": "#f39c12", "HIGH": "#e74c3c"}

st.set_page_config(
    page_title="AI Customer Churn Prediction & Retention Strategy",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_artifacts():
    """Load the trained model + preprocessor once and cache across reruns."""
    return load_artifacts()


def risk_badge(risk_level: str) -> str:
    color = RISK_COLORS.get(risk_level, "#888888")
    return (
        f"<span style='background-color:{color}; color:white; padding:6px 16px; "
        f"border-radius:20px; font-weight:bold; font-size:16px;'>{risk_level} RISK</span>"
    )


def render_recommendations(recommendations, reasons):
    st.markdown("#### Recommended Retention Actions")
    if not recommendations:
        st.info("No specific action recommended for this risk level.")
        return
    for i, (action, reason) in enumerate(zip(recommendations, reasons), start=1):
        st.markdown(f"**{i}. {action}**")
        st.caption(f"Reason: {reason}")


# Load model + preprocessor up front so a missing model gives one clear
# error message instead of failing inside a random section.
try:
    model, preprocessor = get_artifacts()
    artifacts_ok = True
    load_error = None
except FileNotFoundError as e:
    artifacts_ok = False
    load_error = str(e)

st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Go to",
    ["Home / Overview", "Single Customer Prediction", "Batch Prediction",
     "Model Performance", "Business Insights"],
)

if not artifacts_ok:
    st.error(
        f"Could not load trained model/preprocessor: {load_error}\n\n"
        f"Run `python src/train.py` from the project root first, then relaunch this app."
    )
    st.stop()


# ---------------------------------------------------------------------------
# 1. HOME / OVERVIEW
# ---------------------------------------------------------------------------
if section == "Home / Overview":
    st.title("📊 AI Customer Churn Prediction & Retention Strategy")
    st.markdown(
        """
        **Customer churn** is when a customer stops doing business with a
        company — cancels their subscription, switches providers, or simply
        leaves. For a subscription-based business like telecom, churn is one
        of the most expensive problems: acquiring a new customer typically
        costs far more than keeping an existing one.

        This system predicts, for each customer, **how likely they are to
        churn**, classifies that risk into an easy-to-act-on category, and
        recommends a **business retention strategy** tailored to that
        customer's situation.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Type", "Deep Neural Network (DNN)")
    col2.metric("ROC-AUC (test set)", f"{METRICS['ROC-AUC']:.2%}")
    col3.metric("Recall on Churn Class", f"{METRICS['Recall']:.2%}")

    st.markdown(
        """
        ---
        **Important:** this is a *predictive decision-support* tool. Its
        outputs are probabilities and business suggestions based on
        historical patterns — not guarantees about any individual
        customer's future behavior. Use predictions to prioritize outreach,
        not as the sole basis for decisions.
        """
    )


# ---------------------------------------------------------------------------
# 2. SINGLE CUSTOMER PREDICTION
# ---------------------------------------------------------------------------
elif section == "Single Customer Prediction":
    st.title("Single Customer Prediction")
    st.write("Enter a customer's details below to predict their churn risk.")

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
            paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])

        with c2:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox("Multiple Lines", ["No phone service", "No", "Yes"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["No internet service", "No", "Yes"])
            online_backup = st.selectbox("Online Backup", ["No internet service", "No", "Yes"])
            device_protection = st.selectbox("Device Protection", ["No internet service", "No", "Yes"])

        with c3:
            tech_support = st.selectbox("Tech Support", ["No internet service", "No", "Yes"])
            streaming_tv = st.selectbox("Streaming TV", ["No internet service", "No", "Yes"])
            streaming_movies = st.selectbox("Streaming Movies", ["No internet service", "No", "Yes"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment_method = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )

        c4, c5 = st.columns(2)
        with c4:
            monthly_charges = st.number_input("Monthly Charges (₹)", min_value=0.0, value=70.0, step=1.0)
        with c5:
            total_charges = st.number_input("Total Charges (₹)", min_value=0.0, value=840.0, step=1.0)

        submitted = st.form_submit_button("Predict Churn")

    if submitted:
        customer = {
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
            "TotalCharges": total_charges,
        }

        result = run_pipeline(customer, model=model, preprocessor=preprocessor)

        st.markdown("---")
        st.markdown("## CHURN PREDICTION")

        r1, r2, r3 = st.columns(3)
        r1.metric("Prediction", "CHURN" if result["churn_prediction"] == "Yes" else "NO CHURN")
        r2.metric("Churn Probability", f"{result['churn_probability']:.1%}")
        with r3:
            st.markdown("**Risk Level**")
            st.markdown(risk_badge(result["risk_level"]), unsafe_allow_html=True)

        st.progress(min(max(result["churn_probability"], 0.0), 1.0))

        st.markdown("---")
        render_recommendations(result["recommendations"], result["reasons"])


# ---------------------------------------------------------------------------
# 3. BATCH PREDICTION
# ---------------------------------------------------------------------------
elif section == "Batch Prediction":
    st.title("Batch Prediction (CSV Upload)")
    st.write(
        "Upload a CSV with Telco customer records. Required columns:"
    )
    st.code(", ".join(REQUIRED_COLUMNS))

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            raw_df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Could not read the CSV file: {e}")
            st.stop()

        try:
            result_df = run_batch_pipeline(raw_df, model=model, preprocessor=preprocessor)
        except ValueError as e:
            st.error(f"Invalid file: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Something went wrong while processing this file: {e}")
            st.stop()

        st.success(f"Processed {len(result_df)} customer records.")
        st.session_state["batch_result"] = result_df

        st.dataframe(result_df, use_container_width=True)

        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Results as CSV",
            data=csv_bytes,
            file_name="churn_predictions.csv",
            mime="text/csv",
        )
    elif "batch_result" in st.session_state:
        st.info("Showing results from the last uploaded file.")
        st.dataframe(st.session_state["batch_result"], use_container_width=True)


# ---------------------------------------------------------------------------
# 4. MODEL PERFORMANCE
# ---------------------------------------------------------------------------
elif section == "Model Performance":
    st.title("Model Performance")
    st.write(
        "Accuracy alone can be misleading for churn prediction: this "
        "dataset is imbalanced (~26% churn), so a model that always "
        "predicts 'No churn' would still score ~73% accuracy while "
        "catching zero at-risk customers. Recall on the churn class "
        "matters most here, since missing a customer who was about to "
        "leave is the costly mistake."
    )

    cols = st.columns(5)
    for col, (name, value) in zip(cols, METRICS.items()):
        col.metric(name, f"{value:.2%}")

    st.markdown("---")
    st.markdown("### Training & Evaluation Plots")

    plot_files = {
        "Training vs Validation Loss": "loss_curve.png",
        "Training vs Validation Accuracy": "accuracy_curve.png",
        "ROC Curve": "roc_curve.png",
        "Confusion Matrix": "confusion_matrix.png",
    }

    p1, p2 = st.columns(2)
    for i, (title, filename) in enumerate(plot_files.items()):
        path = os.path.join(OUTPUTS_DIR, filename)
        target_col = p1 if i % 2 == 0 else p2
        with target_col:
            st.markdown(f"**{title}**")
            if os.path.exists(path):
                st.image(path, use_container_width=True)
            else:
                st.warning(f"Plot not found: {path}. Run `python src/train.py` to generate it.")


# ---------------------------------------------------------------------------
# 5. BUSINESS INSIGHTS
# ---------------------------------------------------------------------------
elif section == "Business Insights":
    st.title("Business Insights")

    if "batch_result" not in st.session_state:
        st.info(
            "Upload a customer CSV in **Batch Prediction** first to see "
            "aggregate business insights here."
        )
    else:
        df = st.session_state["batch_result"]
        total = len(df)
        churned = (df["Churn_Prediction"] == "Yes").sum()
        high_risk = (df["Risk_Level"] == "HIGH").sum()
        medium_risk = (df["Risk_Level"] == "MEDIUM").sum()
        low_risk = (df["Risk_Level"] == "LOW").sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Customers", total)
        c2.metric("Predicted to Churn", f"{churned} ({churned/total:.1%})")
        c3.metric("High Risk", high_risk)
        c4.metric("Medium / Low Risk", f"{medium_risk} / {low_risk}")

        st.markdown("---")
        risk_counts = df["Risk_Level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"]).fillna(0)
        fig = px.bar(
            x=risk_counts.index, y=risk_counts.values,
            labels={"x": "Risk Level", "y": "Number of Customers"},
            title="Customers by Risk Level",
            color=risk_counts.index,
            color_discrete_map=RISK_COLORS,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Recommended Business Actions")
        if high_risk > 0:
            st.markdown(f"- **{high_risk} high-risk customers** should be prioritized for immediate retention calls.")
        if medium_risk > 0:
            st.markdown(f"- **{medium_risk} medium-risk customers** should receive proactive check-ins this week.")
        if low_risk > 0:
            st.markdown(f"- **{low_risk} low-risk customers** are good candidates for loyalty or upsell offers.")

        st.markdown("### Top Priority Customers (Highest Churn Probability)")
        id_col = "customerID" if "customerID" in df.columns else None
        display_cols = [c for c in [id_col, "Churn_Probability", "Risk_Level", "Top_Recommendation"] if c]
        st.dataframe(
            df.sort_values("Churn_Probability", ascending=False)[display_cols].head(10),
            use_container_width=True,
        )