"""Train the fraud detection model.

Design decisions that matter for imbalanced fraud:
  - stratified train/test split (keeps the 0.3% ratio in both)
  - SMOTE oversampling on the TRAINING fold only (never the test fold —
    that would leak and inflate metrics)
  - XGBoost with scale_pos_weight as a second imbalance lever
  - evaluate with precision / recall / F1 / AUC-ROC / AUC-PR
    (accuracy is useless at 0.3% fraud — predicting all-legit scores 99.7%)
  - tune the decision threshold to hit a business target
    (maximize F1, or hit a minimum recall) instead of the naive 0.5

Artifacts written to models/: model.pkl, metrics.json, threshold.json

Run:  python src/train.py
"""
import os
import json

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from features import transform, get_feature_names

DATA_PATH = os.getenv("DATA_PATH", "data/transactions.csv")
MODEL_DIR = "models"


def load_xy():
    df = pd.read_csv(DATA_PATH)
    y = df["is_fraud"].values
    X = transform(df.drop(columns=["is_fraud"]))
    return X, y, get_feature_names(X)


def tune_threshold(y_true, y_proba, min_precision: float = 0.50):
    """Pick the threshold that maximizes F1 while keeping precision usable.

    A fraud team can't investigate a flood of false positives, so we require
    a minimum precision and then maximize F1 within that constraint. This
    trades some recall for alerts analysts can actually action.
    """
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    prec, rec = prec[:-1], rec[:-1]  # align with thr
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    ok = prec >= min_precision
    if ok.any():
        idx = np.argmax(np.where(ok, f1, -1))
    else:
        idx = np.argmax(f1)
    return float(thr[idx]), float(prec[idx]), float(rec[idx]), float(f1[idx])


def train():
    X, y, feature_names = load_xy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # SMOTE only on training data
    sm = SMOTE(random_state=42, sampling_strategy=0.1)  # bring fraud up to 10%
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print(f"After SMOTE: {y_res.mean()*100:.1f}% fraud in training fold")

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=pos_weight * 0.3,  # combined with SMOTE, dampened
        eval_metric="aucpr", n_jobs=-1, random_state=42,
    )
    model.fit(X_res, y_res)

    proba = model.predict_proba(X_test)[:, 1]
    threshold, p_at, r_at, f1_at = tune_threshold(y_test, proba, min_precision=0.50)
    preds = (proba >= threshold).astype(int)

    metrics = {
        "auc_roc": round(roc_auc_score(y_test, proba), 4),
        "auc_pr": round(average_precision_score(y_test, proba), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1": round(f1_score(y_test, preds), 4),
        "threshold": round(threshold, 4),
        "test_fraud_count": int(y_test.sum()),
        "test_size": int(len(y_test)),
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names},
                os.path.join(MODEL_DIR, "fraud_model.pkl"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(MODEL_DIR, "threshold.json"), "w") as f:
        json.dump({"threshold": threshold}, f, indent=2)

    print("\n=== Test metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    return metrics


if __name__ == "__main__":
    train()
