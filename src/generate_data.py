"""Generate a synthetic but realistic credit-card transaction dataset.

Models real-world fraud patterns:
  - severe class imbalance (~0.3% fraud, like production)
  - fraud correlates with: high amount, unusual hour, high velocity,
    foreign country, new merchant, card-not-present
  - legitimate transactions dominate and overlap fraud in feature space
    (so the problem is genuinely hard, not linearly separable)

Output: data/transactions.csv

Run:  python src/generate_data.py --rows 200000
"""
import argparse
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
CATEGORIES = ["grocery", "gas", "restaurant", "electronics", "travel",
              "online", "atm", "pharmacy", "entertainment", "transfer"]
COUNTRIES = ["US", "US", "US", "US", "US", "CA", "UK", "MX", "IN", "NG"]


def _base_transactions(n: int) -> pd.DataFrame:
    """Legitimate-looking transaction backbone."""
    hour = RNG.integers(0, 24, n)
    amount = np.round(np.abs(RNG.lognormal(mean=3.2, sigma=1.1, size=n)), 2)
    return pd.DataFrame({
        "amount": amount,
        "hour": hour,
        "day_of_week": RNG.integers(0, 7, n),
        "category": RNG.choice(CATEGORIES, n),
        "country": RNG.choice(COUNTRIES, n, p=[.55, .1, .1, .08, .05, .04, .03, .02, .02, .01]),
        "card_present": RNG.choice([0, 1], n, p=[0.35, 0.65]),
        # velocity = # transactions by this card in last hour
        "txn_velocity_1h": RNG.poisson(1.2, n),
        # days since this merchant first seen for the card
        "merchant_age_days": RNG.integers(0, 2000, n),
        "account_age_days": RNG.integers(30, 4000, n),
        "distance_from_home_km": np.round(np.abs(RNG.normal(15, 40, n)), 1),
    })


def _inject_fraud(df: pd.DataFrame, fraud_rate: float) -> pd.DataFrame:
    """Flip a small fraction to fraud and shift their features realistically."""
    n = len(df)
    n_fraud = int(n * fraud_rate)
    fraud_idx = RNG.choice(n, n_fraud, replace=False)
    label = np.zeros(n, dtype=int)
    label[fraud_idx] = 1

    f = df.index.isin(fraud_idx)
    # fraud tends to: larger amounts, odd hours, high velocity, foreign,
    # card-not-present, new merchant, far from home — but with noise/overlap
    df.loc[f, "amount"] *= RNG.uniform(2.0, 8.0, f.sum())
    df.loc[f, "hour"] = RNG.choice([0, 1, 2, 3, 4, 23], f.sum())
    df.loc[f, "txn_velocity_1h"] += RNG.poisson(4, f.sum())
    df.loc[f, "card_present"] = RNG.choice([0, 1], f.sum(), p=[0.85, 0.15])
    df.loc[f, "merchant_age_days"] = RNG.integers(0, 30, f.sum())
    df.loc[f, "distance_from_home_km"] += RNG.uniform(100, 3000, f.sum())
    foreign = RNG.choice(["MX", "IN", "NG", "UK"], f.sum())
    df.loc[f, "country"] = foreign

    df["is_fraud"] = label
    return df


def generate(rows: int, fraud_rate: float, out_path: str):
    df = _base_transactions(rows)
    df = _inject_fraud(df, fraud_rate)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    df["amount"] = df["amount"].round(2)
    df["distance_from_home_km"] = df["distance_from_home_km"].round(1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path}: {rows} rows, "
          f"{df['is_fraud'].sum()} fraud ({df['is_fraud'].mean()*100:.2f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200000)
    ap.add_argument("--fraud-rate", type=float, default=0.003)
    ap.add_argument("--out", default="data/transactions.csv")
    args = ap.parse_args()
    generate(args.rows, args.fraud_rate, args.out)
