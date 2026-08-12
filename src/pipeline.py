"""
pipeline.py
-----------
One clean entry point that combines prediction (predict.py) and retention
strategy (retention.py) into a single call. This is what app.py should use
for the single-customer form, instead of calling predict.py and
retention.py separately.

Does NOT retrain or refit anything -- it only orchestrates the two already-
saved, already-working components.
"""

import pandas as pd

from predict import load_artifacts, predict_single, predict_batch
from retention import get_retention_strategy


def run_pipeline(customer: dict, model=None, preprocessor=None) -> dict:
    """
    Full single-customer pipeline: predict -> classify risk -> recommend.

    Returns:
    {
        "churn_prediction": "Yes" | "No",
        "churn_probability": float,
        "risk_level": "LOW" | "MEDIUM" | "HIGH",
        "recommendations": [str, ...],
        "reasons": [str, ...],   # same order as recommendations
    }
    """
    if model is None or preprocessor is None:
        model, preprocessor = load_artifacts()

    prediction = predict_single(customer, model=model, preprocessor=preprocessor)
    strategy = get_retention_strategy(customer, prediction["risk_level"])

    return {
        "churn_prediction": prediction["churn_prediction"],
        "churn_probability": prediction["churn_probability"],
        "risk_level": prediction["risk_level"],
        "recommendations": strategy["recommendations"],
        "reasons": strategy["reasons"],
    }


def run_batch_pipeline(df: pd.DataFrame, model=None, preprocessor=None) -> pd.DataFrame:
    """
    Full batch pipeline for a CSV of customers. Adds prediction columns
    (via predict.predict_batch) plus a top retention recommendation and
    reason per row -- a full list per row doesn't fit cleanly in a CSV
    cell, so we surface the single most relevant action per customer while
    still running the same rule engine used for single predictions.
    """
    if model is None or preprocessor is None:
        model, preprocessor = load_artifacts()

    predicted = predict_batch(df, model=model, preprocessor=preprocessor)

    top_recommendations = []
    top_reasons = []
    for _, row in predicted.iterrows():
        customer = row.to_dict()
        strategy = get_retention_strategy(customer, row["Risk_Level"])
        if strategy["recommendations"]:
            top_recommendations.append(strategy["recommendations"][0])
            top_reasons.append(strategy["reasons"][0])
        else:
            top_recommendations.append("No action needed")
            top_reasons.append("Risk level does not currently warrant action.")

    predicted["Top_Recommendation"] = top_recommendations
    predicted["Recommendation_Reason"] = top_reasons
    return predicted


if __name__ == "__main__":
    # Checkpoint: run one customer through the full pipeline and confirm
    # every expected key comes back populated.
    print("Loading saved model and preprocessor once...")
    model, preprocessor = load_artifacts()
    print("Loaded successfully.")

    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 90.0,
        "TotalCharges": 270.0,
    }

    result = run_pipeline(sample_customer, model=model, preprocessor=preprocessor)
    print("\nUnified pipeline result:")
    print("Churn Prediction :", result["churn_prediction"])
    print("Churn Probability:", result["churn_probability"])
    print("Risk Level       :", result["risk_level"])
    print("Recommendations  :")
    for action, reason in zip(result["recommendations"], result["reasons"]):
        print(f"  - {action} ({reason})")

    assert all(k in result for k in
               ["churn_prediction", "churn_probability", "risk_level", "recommendations", "reasons"])
    print("\nCheckpoint passed: unified pipeline returns prediction + risk "
          "+ recommendations + reasons without retraining or refitting.")