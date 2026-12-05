"""FastAPI service that scores a new loan applicant.

Run locally:
    uv run uvicorn predict:app --host 0.0.0.0 --port 9696
"""

from __future__ import annotations

import os
import pickle
from datetime import date
from typing import Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from features import prepare_features

MODEL_PATH = os.getenv("MODEL_PATH", "model.bin")
THRESHOLD = float(os.getenv("APPROVAL_THRESHOLD", "0.5"))

with open(MODEL_PATH, "rb") as f_in:
    model = pickle.load(f_in)

app = FastAPI(title="Loan approval prediction")


class Applicant(BaseModel):
    application_date: date = Field(default_factory=date.today)
    age: int
    annual_income: float
    credit_score: int
    employment_status: Literal["Employed", "Self-Employed", "Unemployed"]
    education_level: Literal["High School", "Associate", "Bachelor", "Master", "Doctorate"]
    experience: int
    loan_amount: float
    loan_duration: int
    marital_status: Literal["Single", "Married", "Divorced", "Widowed"]
    number_of_dependents: int
    home_ownership_status: Literal["Own", "Mortgage", "Rent", "Other"]
    monthly_debt_payments: float
    credit_card_utilization_rate: float
    number_of_open_credit_lines: int
    number_of_credit_inquiries: int
    debt_to_income_ratio: float
    bankruptcy_history: int
    loan_purpose: Literal["Home", "Auto", "Education", "Debt Consolidation", "Other"]
    previous_loan_defaults: int
    payment_history: int
    length_of_credit_history: int
    savings_account_balance: float
    checking_account_balance: float
    total_assets: float
    total_liabilities: float
    monthly_income: float
    utility_bills_payment_history: float
    job_tenure: int
    net_worth: float
    base_interest_rate: float
    interest_rate: float
    monthly_loan_payment: float
    total_debt_to_income_ratio: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(applicant: Applicant) -> dict:
    features = prepare_features(pd.DataFrame([applicant.model_dump()]))
    probability = float(model.predict_proba(features.to_dict(orient="records"))[0, 1])
    return {
        "approval_probability": round(probability, 4),
        "approved": probability >= THRESHOLD,
    }
