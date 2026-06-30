"""
CardLens — synthetic credit card transaction generator.
Produces a realistic 30-day transaction dataset with known fraud injections
for XGBoost training and LLM pipeline evaluation.
"""

import random
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

MERCHANTS = [
    # (name, category, avg_amt, fraud_risk)
    ("Amazon",          "Shopping",      85.0,   0.05),
    ("Whole Foods",     "Groceries",     62.0,   0.03),
    ("Delta Airlines",  "Travel",       420.0,   0.08),
    ("Shell Gas",       "Gas",           54.0,   0.04),
    ("Netflix",         "Subscriptions", 15.99,  0.01),
    ("Uber Eats",       "Dining",        37.0,   0.06),
    ("Best Buy",        "Electronics",  215.0,   0.07),
    ("CVS Pharmacy",    "Health",        41.0,   0.03),
    ("Starbucks",       "Dining",         8.5,   0.02),
    ("Marriott Hotels", "Travel",       345.0,   0.09),
    ("Target",          "Shopping",      91.0,   0.04),
    ("Lyft",            "Transport",     23.0,   0.03),
    ("Apple Store",     "Electronics", 1100.0,   0.12),
    # fraud-prone
    ("Casino Royale",   "Entertainment", 980.0,  0.75),
    ("FX Trading Co",   "Financial",    2200.0,  0.88),
    ("Unknown Wire",    "Transfer",     3400.0,  0.94),
    ("Crypto Exchange", "Financial",    1800.0,  0.82),
    ("Gift Card Depot", "Shopping",      500.0,  0.70),
]

CARDHOLDER_PROFILES = [
    {"id": "CH001", "name": "Alice Nguyen",    "credit_limit": 10000, "avg_monthly": 1800},
    {"id": "CH002", "name": "Brian Torres",    "credit_limit": 5000,  "avg_monthly": 900},
    {"id": "CH003", "name": "Priya Kapoor",    "credit_limit": 15000, "avg_monthly": 3200},
    {"id": "CH004", "name": "Marcus Johnson",  "credit_limit": 7500,  "avg_monthly": 1500},
    {"id": "CH005", "name": "Sarah Mitchell",  "credit_limit": 20000, "avg_monthly": 4800},
]


def _sample_amount(base: float, is_fraud: bool) -> float:
    if is_fraud:
        multiplier = np.random.uniform(1.8, 4.5)
    else:
        multiplier = np.random.normal(1.0, 0.25)
        multiplier = max(0.3, multiplier)
    return round(base * multiplier, 2)


def _velocity_flag(txns_df: pd.DataFrame, cardholder_id: str, ts: datetime) -> int:
    """Count transactions for cardholder in past 1 hour."""
    window = ts - timedelta(hours=1)
    mask = (
        (txns_df["cardholder_id"] == cardholder_id)
        & (txns_df["timestamp"] >= window)
        & (txns_df["timestamp"] < ts)
    )
    return int(txns_df[mask].shape[0])


def generate_transactions(n_days: int = 30, fraud_ratio: float = 0.08) -> pd.DataFrame:
    records = []
    end_date = datetime.now().replace(hour=23, minute=59, second=59, microsecond=0)
    start_date = end_date - timedelta(days=n_days)

    n_total = n_days * 12  # ~12 txns/day across all cardholders
    n_fraud = int(n_total * fraud_ratio)

    fraud_indices = set(random.sample(range(n_total), n_fraud))

    partial_df = pd.DataFrame(columns=["cardholder_id", "timestamp"])

    for i in range(n_total):
        is_fraud = i in fraud_indices
        cardholder = random.choice(CARDHOLDER_PROFILES)
        ts = start_date + timedelta(seconds=random.randint(0, int((end_date - start_date).total_seconds())))

        if is_fraud:
            merchant_pool = [m for m in MERCHANTS if m[3] >= 0.5]
        else:
            merchant_pool = [m for m in MERCHANTS if m[3] < 0.5]

        merchant = random.choice(merchant_pool)
        amount = _sample_amount(merchant[2], is_fraud)

        # velocity: count txns in prior 1h for this cardholder
        velocity = _velocity_flag(partial_df, cardholder["id"], ts) if len(partial_df) > 0 else 0

        row = {
            "txn_id":          str(uuid.uuid4())[:8].upper(),
            "cardholder_id":   cardholder["id"],
            "cardholder_name": cardholder["name"],
            "credit_limit":    cardholder["credit_limit"],
            "timestamp":       ts,
            "merchant":        merchant[0],
            "category":        merchant[1],
            "amount":          amount,
            "merchant_risk":   merchant[3],
            "velocity_1h":     velocity,
            "is_fraud":        int(is_fraud),
        }
        records.append(row)
        partial_df = pd.concat([partial_df, pd.DataFrame([{"cardholder_id": cardholder["id"], "timestamp": ts}])], ignore_index=True)

    df = pd.DataFrame(records).sort_values("timestamp").reset_index(drop=True)

    # engineered features
    df["amount_to_limit_ratio"] = (df["amount"] / df["credit_limit"]).round(4)
    df["hour_of_day"] = df["timestamp"].dt.hour
    df["is_weekend"] = df["timestamp"].dt.dayofweek.isin([5, 6]).astype(int)
    df["log_amount"] = np.log1p(df["amount"]).round(4)

    print(f"Generated {len(df)} transactions | fraud: {df['is_fraud'].sum()} ({df['is_fraud'].mean():.1%})")
    return df


if __name__ == "__main__":
    df = generate_transactions()
    df.to_csv("transactions.csv", index=False)
    print(df[["txn_id", "merchant", "category", "amount", "is_fraud"]].head(20).to_string())
