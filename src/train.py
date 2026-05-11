"""Train XGBoost churn model with stratified CV + holdout eval report.

Run:  python -m src.train
Output: models/model.pkl  +  printed eval report
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.features import build_preprocessor, feature_engineer
from src.utils import MODEL_DIR, MODEL_PATH, load_raw, split_xy

RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 0.2


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", model),
    ])


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(y_test, proba)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, pred)
    return {
        "auc": float(auc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, pred, digits=3, zero_division=0
        ),
    }


def main() -> None:
    print("=" * 60)
    print("Churn model training")
    print("=" * 60)

    df = load_raw()
    df = feature_engineer(df)
    X, y = split_xy(df)
    print(f"Rows: {len(df):,}   Churn rate: {y.mean():.1%}")

    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    print(f"scale_pos_weight: {spw:.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    pipeline = build_pipeline(scale_pos_weight=spw)

    print(f"\nRunning {N_SPLITS}-fold stratified CV on training set...")
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv,
                             scoring="roc_auc", n_jobs=-1)
    print(f"  CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
    print(f"  Folds:  {np.round(cv_auc, 4).tolist()}")

    print("\nFitting on full training set...")
    pipeline.fit(X_train, y_train)

    print("\nHoldout evaluation:")
    report = evaluate(pipeline, X_test, y_test)
    print(f"  AUC      : {report['auc']:.4f}")
    print(f"  Precision: {report['precision']:.4f}")
    print(f"  Recall   : {report['recall']:.4f}")
    print(f"  F1       : {report['f1']:.4f}")
    print(f"  Confusion matrix [[TN FP][FN TP]]:")
    print(f"    {report['confusion_matrix']}")
    print("\n" + report["classification_report"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    metrics_path = MODEL_DIR / "metrics.json"
    metrics_path.write_text(json.dumps({
        "cv_auc_mean": float(cv_auc.mean()),
        "cv_auc_std": float(cv_auc.std()),
        "cv_auc_folds": [float(s) for s in cv_auc],
        **{k: v for k, v in report.items() if k != "classification_report"},
    }, indent=2))
    print(f"\nSaved model -> {MODEL_PATH}")
    print(f"Saved metrics -> {metrics_path}")


if __name__ == "__main__":
    main()
