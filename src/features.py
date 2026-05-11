"""Feature engineering + preprocessing pipeline.

Same transforms run at train time and inference time (Streamlit app),
so the pipeline must be self-contained.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges",
                "charge_per_tenure"]

CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "no_services",
]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["charge_per_tenure"] = df["MonthlyCharges"] / (df["tenure"] + 1)
    df["no_services"] = (
        (df["OnlineSecurity"] == "No")
        & (df["TechSupport"] == "No")
        & (df["OnlineBackup"] == "No")
    ).astype(int)
    # SeniorCitizen ships as 0/1 int — cast to str so OrdinalEncoder handles it
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_COLS),
        ("cat", categorical, CATEGORICAL_COLS),
    ])


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience wrapper applied before the sklearn pipeline."""
    return add_features(df)
