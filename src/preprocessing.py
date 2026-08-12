"""
preprocessing.py
-----------------
Handles loading, cleaning, and transforming the Telco Customer Churn dataset
for the churn prediction DNN.

WHY EACH STEP MATTERS (read before editing):
1. Dataset loading        -> get raw data into a DataFrame we can inspect.
2. Data inspection        -> confirm shape, dtypes, no surprises.
3. Missing-value handling -> TotalCharges is stored as a string and contains
                              11 blank values (" ") for customers with 0
                              tenure. We convert to numeric and fill those
                              rows with 0, since a brand-new customer has
                              paid nothing yet -- that's a known fact about
                              this dataset, not a guess.
4. Duplicate checking      -> drop exact duplicate rows if any exist.
5. Data type conversion    -> SeniorCitizen is 0/1 int but conceptually
                              categorical; TotalCharges must become float.
6. Encoding                -> One-Hot Encode all categorical columns so the
                              DNN receives purely numeric input.
7. Scaling                 -> StandardScaler on the 3 numeric columns
                              (tenure, MonthlyCharges, TotalCharges) so no
                              single feature dominates due to scale.
8. Train/val/test split    -> 70/15/15 stratified split so the churn class
                              ratio is preserved in every split.
9. Class distribution      -> printed so we know the target is imbalanced
                              (~26% churn) before training.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib

RAW_DATA_PATH = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODELS_DIR = "models"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
# SeniorCitizen is 0/1 already but is really a Yes/No field dressed up as an
# int, so we cast it to string before encoding and treat it as categorical.
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET_COL = "Churn"
ID_COL = "customerID"


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV. Raises a clear, friendly error if it's missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Download it from "
            f"https://www.kaggle.com/datasets/blastchar/telco-customer-churn "
            f"and place the CSV in the data/ folder."
        )
    return pd.read_csv(path)


def inspect_data(df: pd.DataFrame) -> None:
    """Print a quick summary so we can sanity-check the raw data."""
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nMissing values per column:\n", df.isnull().sum())
    non_numeric = df[pd.to_numeric(df["TotalCharges"], errors="coerce").isnull()]
    print(f"\nRows where TotalCharges is not numeric: {len(non_numeric)}")
    if len(non_numeric) > 0:
        print(non_numeric[["customerID", "tenure", "TotalCharges"]].head())


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix known data quality issues:
    - TotalCharges is read as a string ('object') because some rows contain
      a blank space " " instead of a number. We coerce to numeric and fill
      those specific rows with 0 -- they all have tenure == 0 (brand-new
      customers who haven't been billed yet), so 0 is the correct value,
      not an arbitrary guess.
    - Drop exact duplicate rows if any exist.
    - Recast SeniorCitizen from 0/1 to No/Yes for consistent encoding.
    """
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isnull().sum()
    if n_missing > 0:
        print(f"Found {n_missing} blank TotalCharges values (new customers, "
              f"tenure=0). Filling with 0.")
        df["TotalCharges"] = df["TotalCharges"].fillna(0)

    before = len(df)
    df = df.drop_duplicates()
    if len(df) < before:
        print(f"Dropped {before - len(df)} duplicate rows.")

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    return df


def split_data(df: pd.DataFrame):
    """
    Stratified 70/15/15 train/val/test split. Stratifying on the target
    keeps the ~26% churn rate consistent across all three splits, which
    matters because the classes are imbalanced.
    """
    X = df.drop(columns=[TARGET_COL, ID_COL])
    y = df[TARGET_COL].map({"Yes": 1, "No": 0})

    print("\nClass distribution (full dataset):")
    print(y.value_counts(normalize=True).rename("proportion"))

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor() -> ColumnTransformer:
    """
    One ColumnTransformer that scales numeric columns (StandardScaler) and
    one-hot encodes categorical columns. It must be FIT ONLY on X_train to
    avoid leaking validation/test information into training.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )


def fit_and_save_preprocessor(X_train: pd.DataFrame, save_dir: str = MODELS_DIR):
    """Fit the preprocessor on training data only, then save it to disk."""
    os.makedirs(save_dir, exist_ok=True)
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    joblib.dump(preprocessor, os.path.join(save_dir, "preprocessor.joblib"))
    print(f"Saved preprocessor to {save_dir}/preprocessor.joblib")
    return preprocessor


def load_preprocessor(save_dir: str = MODELS_DIR) -> ColumnTransformer:
    path = os.path.join(save_dir, "preprocessor.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No saved preprocessor at '{path}'. Run 'python src/train.py' first."
        )
    return joblib.load(path)


if __name__ == "__main__":
    # Checkpoint: run this file directly to confirm loading + cleaning +
    # splitting + encoding all work before we build the model.
    df = load_data()
    inspect_data(df)
    df = clean_data(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    preprocessor = fit_and_save_preprocessor(X_train)

    X_train_transformed = preprocessor.transform(X_train)
    print("\nTransformed training shape:", X_train_transformed.shape)
    print("Checkpoint passed: data loads, cleans, splits, and encodes correctly.")