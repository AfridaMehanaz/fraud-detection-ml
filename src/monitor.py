"""Data drift detection using Population Stability Index (PSI).

In production, feature distributions shift over time (new fraud tactics,
changing customer behavior). A model trained on old data silently degrades.
This module compares a reference distribution (training) to live/current
data and flags drift so retraining can be triggered.

PSI interpretation (industry standard):
  < 0.10  -> no significant shift
  0.10-0.25 -> moderate shift, monitor
  > 0.25  -> major shift, retrain

Run:  python src/monitor.py
"""
import numpy as np
import pandas as pd


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between two numeric distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    cuts = np.percentile(reference, quantiles)
    cuts[0], cuts[-1] = -np.inf, np.inf
    ref_pct = np.histogram(reference, bins=cuts)[0] / len(reference)
    cur_pct = np.histogram(current, bins=cuts)[0] / len(current)
    # avoid divide-by-zero
    ref_pct = np.where(ref_pct == 0, 1e-6, ref_pct)
    cur_pct = np.where(cur_pct == 0, 1e-6, cur_pct)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def check_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                numeric_cols: list) -> dict:
    report = {}
    for col in numeric_cols:
        score = psi(reference_df[col].values, current_df[col].values)
        status = ("ok" if score < 0.10 else
                  "monitor" if score < 0.25 else "retrain")
        report[col] = {"psi": round(score, 4), "status": status}
    worst = max(report.values(), key=lambda d: d["psi"])
    report["_overall"] = {
        "max_psi": worst["psi"],
        "action": worst["status"],
        "should_retrain": worst["status"] == "retrain",
    }
    return report


if __name__ == "__main__":
    # demo: compare training data to a drifted sample
    df = pd.read_csv("data/transactions.csv")
    numeric = ["amount", "hour", "txn_velocity_1h", "distance_from_home_km",
               "merchant_age_days", "account_age_days"]
    ref = df.sample(frac=0.5, random_state=1)
    cur = df.drop(ref.index).copy()
    # simulate a strong distribution shift (new fraud wave / behavior change)
    cur["amount"] *= 3.0
    cur["hour"] = np.clip(cur["hour"] + 8, 0, 23)
    cur["txn_velocity_1h"] += 5
    report = check_drift(ref, cur, numeric)
    import json
    print(json.dumps(report, indent=2))
