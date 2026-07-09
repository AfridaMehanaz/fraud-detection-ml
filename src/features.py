"""Feature engineering for fraud detection.

Turns raw transaction rows into model-ready features:
  - cyclical encoding of hour (sin/cos) so 23:00 and 00:00 are 'close'
  - log-transform of skewed monetary/distance fields
  - risk flags (odd hour, far from home, new merchant, high velocity)
  - one-hot for category, target/frequency-safe handling for country

Kept as a single transform() used by BOTH training and serving so there is
no train/serve skew.
"""
import numpy as np
import pandas as pd

HIGH_RISK_COUNTRIES = {"NG", "MX", "IN"}
CATEGORIES = ["grocery", "gas", "restaurant", "electronics", "travel",
              "online", "atm", "pharmacy", "entertainment", "transfer"]

FEATURE_COLUMNS = None  # set after first transform, used to align serving


def transform(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    # monetary / distance: log1p to tame skew
    out["log_amount"] = np.log1p(df["amount"])
    out["log_distance"] = np.log1p(df["distance_from_home_km"])

    # cyclical hour
    out["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # raw numerics
    out["day_of_week"] = df["day_of_week"]
    out["card_present"] = df["card_present"]
    out["txn_velocity_1h"] = df["txn_velocity_1h"]
    out["merchant_age_days"] = df["merchant_age_days"]
    out["account_age_days"] = df["account_age_days"]

    # engineered risk flags
    out["is_odd_hour"] = df["hour"].isin([0, 1, 2, 3, 4]).astype(int)
    out["is_new_merchant"] = (df["merchant_age_days"] < 30).astype(int)
    out["is_far_from_home"] = (df["distance_from_home_km"] > 100).astype(int)
    out["is_high_velocity"] = (df["txn_velocity_1h"] > 5).astype(int)
    out["is_high_risk_country"] = df["country"].isin(HIGH_RISK_COUNTRIES).astype(int)
    out["amount_per_account_age"] = df["amount"] / (df["account_age_days"] + 1)

    # one-hot category (fixed set so serving matches training)
    for c in CATEGORIES:
        out[f"cat_{c}"] = (df["category"] == c).astype(int)

    return out


def get_feature_names(df_transformed: pd.DataFrame) -> list:
    return list(df_transformed.columns)
