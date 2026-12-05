"""Send one sample applicant to the running service.

Usage (with the service running on port 9696):
    uv run python test_predict.py [--url http://localhost:9696/predict]
"""

import argparse

import requests

applicant = {
    "application_date": "2025-06-15",
    "age": 45,
    "annual_income": 120000,
    "credit_score": 720,
    "employment_status": "Employed",
    "education_level": "Master",
    "experience": 22,
    "loan_amount": 15000,
    "loan_duration": 36,
    "marital_status": "Married",
    "number_of_dependents": 2,
    "home_ownership_status": "Own",
    "monthly_debt_payments": 300,
    "credit_card_utilization_rate": 0.2,
    "number_of_open_credit_lines": 3,
    "number_of_credit_inquiries": 1,
    "debt_to_income_ratio": 0.2,
    "bankruptcy_history": 0,
    "loan_purpose": "Home",
    "previous_loan_defaults": 0,
    "payment_history": 30,
    "length_of_credit_history": 15,
    "savings_account_balance": 20000,
    "checking_account_balance": 5000,
    "total_assets": 250000,
    "total_liabilities": 50000,
    "monthly_income": 10000,
    "utility_bills_payment_history": 0.9,
    "job_tenure": 8,
    "net_worth": 200000,
    "base_interest_rate": 0.15,
    "interest_rate": 0.15,
    "monthly_loan_payment": 520,
    "total_debt_to_income_ratio": 0.08,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:9696/predict")
    args = parser.parse_args()

    response = requests.post(args.url, json=applicant, timeout=10)
    response.raise_for_status()
    print(response.json())
