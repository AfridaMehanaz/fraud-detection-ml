"""Tests for the fraud pipeline. Run: pytest tests/ -v

Covers feature engineering, drift detection, and (if a model exists) scoring.
The feature and drift tests need no trained model or API key, so they always
run in CI; the scoring test skips gracefully if the model artifact is absent.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import features  # noqa: E402
import monitor    # noqa: E402


def _sample_row():
    return {
        "amount": 100.0, "hour": 14, "day_of_week": 2, "category": "grocery",
        "country": "US", "card_present": 1, "txn_velocity_1h": 1,
        "merchant_age_days": 500, "account_age_days": 1000,
        "distance_from_home_km": 8.0,
    }


# ---- feature engineering ----

def test_transform_produces_expected_columns():
    df = pd.DataFrame([_sample_row()])
    X = features.transform(df)
    assert "log_amount" in X.columns
    assert "hour_sin" in X.columns and "hour_cos" in X.columns
    assert "cat_grocery" in X.columns
    assert X.isna().sum().sum() == 0


def test_cyclical_hour_bounds():
    df = pd.DataFrame([dict(_sample_row(), hour=0), dict(_sample_row(), hour=23)])
    X = features.transform(df)
    assert (X["hour_sin"].abs() <= 1).all()
    assert (X["hour_cos"].abs() <= 1).all()


def test_risk_flags_fire():
    row = dict(_sample_row(), hour=3, distance_from_home_km=500,
               merchant_age_days=5, txn_velocity_1h=9, country="NG")
    X = features.transform(pd.DataFrame([row]))
    assert X["is_odd_hour"].iloc[0] == 1
    assert X["is_far_from_home"].iloc[0] == 1
    assert X["is_new_merchant"].iloc[0] == 1
    assert X["is_high_velocity"].iloc[0] == 1
    assert X["is_high_risk_country"].iloc[0] == 1


def test_no_train_serve_skew_column_count():
    """Single-row (serving) transform yields same columns as batch (training)."""
    one = features.transform(pd.DataFrame([_sample_row()]))
    many = features.transform(pd.DataFrame([_sample_row()] * 50))
    assert list(one.columns) == list(many.columns)


# ---- drift detection ----

def test_psi_zero_for_identical_distributions():
    x = np.random.default_rng(0).normal(size=5000)
    assert monitor.psi(x, x.copy()) < 0.01


def test_psi_high_for_shifted_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    cur = rng.normal(5, 1, 5000)  # big mean shift
    assert monitor.psi(ref, cur) > 0.25


def test_check_drift_flags_retrain():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"amount": rng.normal(50, 10, 3000)})
    cur = pd.DataFrame({"amount": rng.normal(200, 10, 3000)})
    report = monitor.check_drift(ref, cur, ["amount"])
    assert report["_overall"]["should_retrain"] is True


# ---- scoring (skips if model not trained) ----

@pytest.mark.skipif(not os.path.exists("models/fraud_model.pkl"),
                    reason="model artifact not present")
def test_model_scores_fraud_higher_than_legit():
    import predict
    m = predict.FraudModel()
    fraud = m.score(dict(_sample_row(), amount=5000, hour=3, country="NG",
                         card_present=0, txn_velocity_1h=9, merchant_age_days=3,
                         account_age_days=30, distance_from_home_km=2000))
    legit = m.score(_sample_row())
    assert fraud["fraud_probability"] > legit["fraud_probability"]
