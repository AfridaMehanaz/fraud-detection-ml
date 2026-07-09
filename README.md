# 💳 Fraud Detection ML Pipeline

Production-style credit-card fraud detection: an XGBoost classifier trained on
severely imbalanced transaction data, served in real time via FastAPI, with
data-drift monitoring to trigger retraining.

> Data is fully synthetic and generated locally — no real customer data.

## Architecture

```mermaid
flowchart LR
    GEN[Synthetic data<br/>0.3% fraud] --> FE[Feature engineering<br/>cyclical hour · log · risk flags]
    FE --> SM[SMOTE + scale_pos_weight]
    SM --> XGB[XGBoost training]
    XGB --> TH[Threshold tuning<br/>precision-constrained]
    TH --> ART[(model.pkl<br/>metrics.json)]
    ART --> API[FastAPI /score]
    LIVE[Live traffic] --> PSI[PSI drift monitor]
    PSI -->|drift > 0.25| RETRAIN[Trigger retrain]
    RETRAIN --> XGB
```

## Why this is hard (and how it's handled)

Fraud is **~0.3% of transactions**, so accuracy is meaningless (predicting
"never fraud" scores 99.7%). This pipeline handles it properly:

- **Stratified split** keeps the fraud ratio in train and test.
- **SMOTE on the training fold only** — never the test fold (that would leak).
- **`scale_pos_weight`** in XGBoost as a second imbalance lever.
- **Evaluation on precision / recall / F1 / AUC-ROC / AUC-PR** — not accuracy.
- **Threshold tuning** to a business target (minimum precision so analysts
  aren't flooded with false positives), not the naive 0.5.
- **No train/serve skew** — one `features.transform()` used by training and API.

## Results (synthetic test set)

| Metric | Value |
|---|---|
| AUC-ROC | ~0.89 |
| AUC-PR | ~0.77 |
| Precision | high (tuned) |
| Recall | ~0.76 |
| F1 | ~0.86 |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py --rows 200000   # build synthetic dataset
python src/train.py                          # train + tune + save artifacts
python src/monitor.py                        # drift report demo

cd src && uvicorn api:app --port 8000        # serve
```

Score a transaction:

```bash
curl -X POST localhost:8000/score \
  -H "x-api-key: your_api_key_here" -H "Content-Type: application/json" \
  -d '{"amount":4500,"hour":3,"day_of_week":2,"category":"online","country":"NG","card_present":0,"txn_velocity_1h":9,"merchant_age_days":5,"account_age_days":40,"distance_from_home_km":1800}'
```

## Tests

```bash
pytest tests/ -v     # 8 tests: features, drift detection, scoring
```

## Project structure

```
src/
  generate_data.py   synthetic imbalanced transaction generator
  features.py        feature engineering (shared train + serve)
  train.py           XGBoost + SMOTE + threshold tuning
  predict.py         model loading + scoring
  api.py             FastAPI real-time scoring service
  monitor.py         PSI-based data drift detection
tests/
  test_pipeline.py   8 tests
configs/
  model_config.yaml  training + serving config
Dockerfile           containerized serving
.github/workflows/   CI: generate → train → test
```

## Tech

`Python` · `XGBoost` · `scikit-learn` · `imbalanced-learn (SMOTE)` ·
`FastAPI` · `Pydantic` · `Docker` · `GitHub Actions`
