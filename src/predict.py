"""Prediction logic — load model once, score transactions.

Reused by the FastAPI service and the tests, so scoring behaves identically
in serving and in CI.
"""
import os
import json

import joblib
import pandas as pd

from features import transform

MODEL_PATH = os.getenv("MODEL_PATH", "models/fraud_model.pkl")
THRESHOLD_PATH = os.getenv("THRESHOLD_PATH", "models/threshold.json")


class FraudModel:
    def __init__(self, model_path: str = MODEL_PATH, threshold_path: str = THRESHOLD_PATH):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.features = bundle["features"]
        with open(threshold_path) as f:
            self.threshold = json.load(f)["threshold"]

    def score(self, txn: dict) -> dict:
        """Score a single transaction dict -> probability + decision."""
        df = pd.DataFrame([txn])
        X = transform(df)
        # align columns to training feature order (defensive against drift)
        X = X.reindex(columns=self.features, fill_value=0)
        proba = float(self.model.predict_proba(X)[:, 1][0])
        is_fraud = proba >= self.threshold
        return {
            "fraud_probability": round(proba, 4),
            "is_fraud": bool(is_fraud),
            "threshold": self.threshold,
            "risk": "high" if proba >= self.threshold else
                    "medium" if proba >= self.threshold * 0.5 else "low",
        }
