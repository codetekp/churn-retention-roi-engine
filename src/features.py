"""Feature engineering, the leakage-safe split, and the preprocessing ColumnTransformer.

Order matters:
  1. add_features()     row-wise only (no dataset statistics) -> safe before the split
  2. split_data()       stratified 80/20, before ANY learned transformation
  3. build_preprocessor() imputer/scaler/encoder live inside the model Pipeline, so they
                        are fitted on training rows only (and on each CV fold's train part).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import RANDOM_STATE, TEST_SIZE
from src.data import ADDON_COLUMNS, TARGET

NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen",
    "avg_monthly_spend", "active_service_count",
]
CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    *ADDON_COLUMNS, "Contract", "PaperlessBilling", "PaymentMethod", "tenure_bucket",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TENURE_BINS = [-1, 12, 24, 48, np.inf]
TENURE_LABELS = ["0-12m", "13-24m", "25-48m", "49m+"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 3 business features. Each uses only values from the same row."""
    df = df.copy()
    # Lifetime spend per month; brand-new customers (tenure 0) fall back to this month's bill.
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"].replace(0, np.nan), df["MonthlyCharges"]
    )
    df["tenure_bucket"] = pd.cut(df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(object)
    services = (df[["PhoneService", "MultipleLines", *ADDON_COLUMNS]] == "Yes").sum(axis=1)
    df["active_service_count"] = services + df["InternetService"].isin(["DSL", "Fiber optic"])
    # Plain object dtype keeps scikit-learn's imputer/encoder behaviour predictable.
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].astype(object)
    return df


def split_data(df: pd.DataFrame):
    """Stratified 80/20 split. Returns X_train, X_test, y_train, y_test."""
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def pretty_name(feature: str) -> str:
    """'cat__Contract_Month-to-month' -> 'Contract = Month-to-month'; 'num__tenure' -> 'tenure'."""
    if feature.startswith("num__"):
        return feature[5:]
    if feature.startswith("cat__"):
        body = feature[5:]
        for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            if body.startswith(col + "_"):
                return f"{col} = {body[len(col) + 1:]}"
        return body
    return feature
