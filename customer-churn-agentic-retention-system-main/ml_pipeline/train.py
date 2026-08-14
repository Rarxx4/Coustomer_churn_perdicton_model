"""Phase 1: trains all 5 candidate models on the same preprocessed split, compares them
on Accuracy/Precision/Recall/F1/ROC-AUC, and writes artifacts/model_comparison.json.

Run standalone: python -m ml_pipeline.train
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from ml_pipeline.data_loader import load_raw_dataset
from ml_pipeline.models import build_default_models
from ml_pipeline.preprocessing import RAW_DROP_COLUMNS, TARGET, build_preprocessing_pipeline, get_feature_names

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def prepare_train_test(random_state: int = 42, test_size: float = 0.2):
    df = load_raw_dataset()
    y = df[TARGET].map({"Yes": 1, "No": 0})
    X = df.drop(columns=[c for c in RAW_DROP_COLUMNS + [TARGET] if c in df.columns])
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def evaluate(model, X_test_t, y_test) -> dict:
    y_pred = model.predict(X_test_t)
    y_prob = model.predict_proba(X_test_t)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }


def run_comparison(n_trials_note: str = "baseline (untuned) configs") -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = prepare_train_test()

    preprocessor = build_preprocessing_pipeline()
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_test_t = preprocessor.transform(X_test)

    # Keep feature names attached through fit — models are served named DataFrames at
    # inference time (see PredictionService), so training on named data avoids a
    # sklearn "fitted without feature names" mismatch warning at serving time.
    feature_names = get_feature_names(preprocessor)
    X_train_t = pd.DataFrame(X_train_t, columns=feature_names)
    X_test_t = pd.DataFrame(X_test_t, columns=feature_names)

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    models = build_default_models(scale_pos_weight)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        n_jobs = 1 if name == "CatBoost" else -1
        cv_scores = cross_val_score(model, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=n_jobs)
        model.fit(X_train_t, y_train)
        metrics = evaluate(model, X_test_t, y_test)
        metrics["cv_roc_auc_mean"] = float(cv_scores.mean())
        metrics["cv_roc_auc_std"] = float(cv_scores.std())
        results[name] = metrics
        print(f"  {name}: ROC-AUC={metrics['roc_auc']:.4f}  Accuracy={metrics['accuracy']:.4f}")

    best_model_name = max(results, key=lambda k: results[k]["roc_auc"])

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_note": n_trials_note,
        "results": results,
        "best_model_name": best_model_name,
        "selection_metric": "roc_auc",
    }
    with open(ARTIFACTS_DIR / "model_comparison.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nBest model by ROC-AUC: {best_model_name} ({results[best_model_name]['roc_auc']:.4f})")
    print(f"Report saved to {ARTIFACTS_DIR / 'model_comparison.json'}")
    return report


if __name__ == "__main__":
    run_comparison()
