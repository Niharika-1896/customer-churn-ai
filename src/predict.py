"""
predict.py
----------
Inference only. This module NEVER trains a model and NEVER refits the
preprocessor -- it strictly loads what train.py already saved
(models/churn_dnn.keras and models/preprocessor.joblib) and uses them to
score new customers.

Supports:
    - predict_single(customer_dict)  -> one customer, as a plain dict
    - predict_batch(df)              -> many customers, as a DataFrame
      (this is what app.py's CSV upload feature calls)

Both return churn probability, predicted churn status, and a risk level.
Risk-factor extraction and retention recommendations are handled in
explainability.py / retention.py, not here -- this file's job is strictly
prediction.
"""

import os
import pandas as pd
import numpy as np
from tensorflow import keras
import joblib

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "churn_dnn.keras")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.joblib")

# Same columns the preprocessor was fit on (see preprocessing.py).
# Kept here too so predict.py can validate incoming data on its own.
REQUIRED_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges",
]

# Business-rule thresholds for converting probability into a risk label.
# These are deliberately simple constants (not hard-coded model behavior)
# so they can be tuned later without touching the model itself.
RISK_LOW_MAX = 0.30
RISK_MEDIUM_MAX = 0.60


def load_artifacts(models_dir: str = MODELS_DIR):
    """
    Load the trained DNN and the fitted preprocessor from disk.
    Raises a clear, friendly error if either file is missing, instead of
    a raw stack trace -- this is the error Streamlit will show the user.
    """
    model_path = os.path.join(models_dir, "churn_dnn.keras")
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model found at '{model_path}'. Run "
            f"'python src/train.py' first to train and save it."
        )
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(
            f"No saved preprocessor found at '{preprocessor_path}'. Run "
            f"'python src/train.py' first to fit and save it."
        )

    model = keras.models.load_model(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor


def _normalize_senior_citizen(df: pd.DataFrame) -> pd.DataFrame:
    """
    The preprocessor was fit expecting SeniorCitizen as the strings
    'No'/'Yes' (see preprocessing.clean_data). Incoming data -- especially
    a single customer typed into a Streamlit form -- may instead arrive as
    the raw dataset's original 0/1 integers. This normalizes either input
    to the string form the preprocessor expects.
    """
    df = df.copy()
    if df["SeniorCitizen"].dtype != object:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


def _clean_for_inference(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight version of preprocessing.clean_data() for NEW, unseen data
    (no Churn column, may or may not have customerID). Handles the same
    TotalCharges blank-value issue the training data had, since a batch CSV
    of new/short-tenure customers can easily contain the same blanks.
    """
    df = df.copy()

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input is missing required column(s): {missing_cols}. "
            f"Expected columns: {REQUIRED_COLUMNS}"
        )

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df = _normalize_senior_citizen(df)

    return df


def _risk_level(probability: float) -> str:
    """Convert a churn probability into a business-friendly risk label."""
    if probability <= RISK_LOW_MAX:
        return "LOW"
    elif probability <= RISK_MEDIUM_MAX:
        return "MEDIUM"
    else:
        return "HIGH"


def predict_single(customer: dict, model=None, preprocessor=None) -> dict:
    """
    Predict churn for one customer.

    customer: dict with the keys listed in REQUIRED_COLUMNS
               (SeniorCitizen may be 0/1 or 'No'/'Yes').
    model, preprocessor: optional, pass these in to avoid reloading from
               disk on every call (Streamlit should load once and reuse).

    Returns: {
        "churn_prediction": "Yes" | "No",
        "churn_probability": float (0-1),
        "risk_level": "LOW" | "MEDIUM" | "HIGH",
    }
    """
    if model is None or preprocessor is None:
        model, preprocessor = load_artifacts()

    df = pd.DataFrame([customer])
    df = _clean_for_inference(df)

    X = preprocessor.transform(df[REQUIRED_COLUMNS])
    probability = float(model.predict(X, verbose=0).ravel()[0])

    return {
        "churn_prediction": "Yes" if probability >= 0.5 else "No",
        "churn_probability": round(probability, 4),
        "risk_level": _risk_level(probability),
    }


def predict_batch(df: pd.DataFrame, model=None, preprocessor=None) -> pd.DataFrame:
    """
    Predict churn for many customers at once (e.g. an uploaded CSV).

    df: DataFrame containing at least REQUIRED_COLUMNS. A 'customerID'
        column is preserved in the output if present, but not required.

    Returns the ORIGINAL DataFrame with three new columns appended:
        Churn_Prediction, Churn_Probability, Risk_Level
    """
    if model is None or preprocessor is None:
        model, preprocessor = load_artifacts()

    cleaned = _clean_for_inference(df)
    X = preprocessor.transform(cleaned[REQUIRED_COLUMNS])
    probabilities = model.predict(X, verbose=0).ravel()

    result = df.copy()
    result["Churn_Probability"] = np.round(probabilities, 4)
    result["Churn_Prediction"] = np.where(probabilities >= 0.5, "Yes", "No")
    result["Risk_Level"] = [_risk_level(p) for p in probabilities]

    return result


if __name__ == "__main__":
    # Checkpoint: confirm the saved model + preprocessor load correctly,
    # and that a single hand-built customer produces a sane prediction.
    print("Loading saved model and preprocessor...")
    model, preprocessor = load_artifacts()
    print("Loaded successfully.")

    sample_customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 8,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 75.0,
        "TotalCharges": 600.0,
    }

    result = predict_single(sample_customer, model=model, preprocessor=preprocessor)
    print("\nSample high-risk-profile customer prediction:")
    print(result)

    print("\nCheckpoint passed: model and preprocessor load correctly and "
          "produce a prediction without retraining or refitting anything.")