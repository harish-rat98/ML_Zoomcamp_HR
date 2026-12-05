"""Shared feature preparation used by the notebook, train.py and predict.py."""

from __future__ import annotations

import re

import pandas as pd

TARGET = "loan_approved"

# RiskScore is generated AFTER the approval decision (it is multiplied by 0.8
# for approved loans in "CSV Generation.py"), so it leaks the target.
# ApplicationDate is replaced by the month it falls in.
DROP_COLUMNS = ["risk_score", "application_date"]

CATEGORICAL = [
    "employment_status",
    "education_level",
    "marital_status",
    "home_ownership_status",
    "loan_purpose",
]


def to_snake_case(name: str) -> str:
    """'CreditCardUtilizationRate' -> 'credit_card_utilization_rate'."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [to_snake_case(c) for c in df.columns]
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw applicant columns into model features (no target)."""
    df = df.copy()
    if "application_date" in df.columns:
        df["application_month"] = pd.to_datetime(df["application_date"]).dt.month
    df = df.drop(columns=[c for c in DROP_COLUMNS + [TARGET] if c in df.columns])
    for col in CATEGORICAL:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.replace(" ", "_")
    return df
