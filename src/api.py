"""FastAPI service for real-time fraud scoring.

Endpoints:
  GET  /health         -> liveness + model metadata
  POST /score          -> score one transaction (API-key protected)
  GET  /metrics        -> last training metrics

Run:  uvicorn api:app --port 8000  (from inside src/)
Test: curl -X POST localhost:8000/score -H "x-api-key: your_api_key_here" \
        -H "Content-Type: application/json" -d '{...transaction...}'
"""
import os
import json

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from predict import FraudModel

API_KEY = os.getenv("API_KEY", "your_api_key_here")

app = FastAPI(title="Fraud Detection API", version="1.0")
_model = None


def get_model() -> FraudModel:
    global _model
    if _model is None:
        _model = FraudModel()
    return _model


class Transaction(BaseModel):
    amount: float = Field(..., ge=0)
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    category: str
    country: str
    card_present: int = Field(..., ge=0, le=1)
    txn_velocity_1h: int = Field(..., ge=0)
    merchant_age_days: int = Field(..., ge=0)
    account_age_days: int = Field(..., ge=0)
    distance_from_home_km: float = Field(..., ge=0)


def _check_key(x_api_key: str | None):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing API key")


@app.get("/health")
def health():
    m = get_model()
    return {"status": "ok", "n_features": len(m.features), "threshold": m.threshold}


@app.get("/metrics")
def metrics():
    try:
        with open(os.getenv("METRICS_PATH", "models/metrics.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="metrics not found — train first")


@app.post("/score")
def score(txn: Transaction, x_api_key: str | None = Header(default=None)):
    _check_key(x_api_key)
    return get_model().score(txn.model_dump())
