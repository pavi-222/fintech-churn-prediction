import numpy as np
import pandas as pd

ID_COL = "customer_id"
TARGET = "churn_90d"

CAT_COLS = ["region", "employment_type", "app_plan", "risk_segment"]
NUM_COLS = [
    "age",
    "annual_income_inr",
    "account_tenure_months",
    "monthly_transactions",
    "monthly_spend_inr",
    "average_balance_inr",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
]
BIN_COLS = ["has_savings_goal", "auto_save_enabled"]

# Engineered features (all numeric)
ENG_COLS = ["spend_to_income", "balance_to_spend", "friction_score", "inactive_30d"]

MONEY_COLS = ["annual_income_inr", "monthly_spend_inr", "average_balance_inr"]
COUNT_COLS = [
    "account_tenure_months",
    "monthly_transactions",
    "failed_payments_6m",
    "support_tickets_6m",
    "days_since_last_login",
]

MODEL_NUM_COLS = NUM_COLS + ENG_COLS
FEATURE_COLS = MODEL_NUM_COLS + BIN_COLS + CAT_COLS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Safe for one row (app) or the full dataset."""
    df = df.copy()
    monthly_income = (df["annual_income_inr"] / 12).replace(0, np.nan)
    # Share of monthly income that flows through the account
    df["spend_to_income"] = (df["monthly_spend_inr"] / monthly_income).fillna(0)
    # How many months of spending the balance covers
    df["balance_to_spend"] = df["average_balance_inr"] / (df["monthly_spend_inr"] + 1)
    # Bad experiences: failed payments + support tickets in 6 months
    df["friction_score"] = df["failed_payments_6m"] + df["support_tickets_6m"]
    # Has not logged in for over a month
    df["inactive_30d"] = (df["days_since_last_login"] > 30).astype(int)
    return df
