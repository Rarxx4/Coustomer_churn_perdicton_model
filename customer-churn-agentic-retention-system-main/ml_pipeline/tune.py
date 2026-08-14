"""Phase 1: Optuna hyperparameter tuning of the ROC-AUC winner from train.py, then a final
refit on the FULL dataset (train+test) with the tuned params for the shipped production
artifact — the held-out test set is only ever used for reporting, never for the final fit.

Run standalone: python -m ml_pipeline.tune
Requires artifacts/model_comparison.json to already exist (run train.py first).
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from ml_pipeline.data_loader import load_raw_dataset
from ml_pipeline.models import build_model, suggest_params
from ml_pipeline.preprocessing import (
    RAW_DROP_COLUMNS,
    TARGET,
    build_preprocessing_pipeline,
    get_feature_names,
)
from ml_pipeline.train import evaluate, prepare_train_test

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _load_comparison_report() -> dict:
    comparison_path = ARTIFACTS_DIR / "model_comparison.json"
    if not comparison_path.exists():
        raise FileNotFoundError(
            f"{comparison_path} not found. Run `python -m ml_pipeline.train` first."
        )
    with open(comparison_path) as f:
        return json.load(f)


def tune_best_model(n_trials: int = 40) -> dict:
    comparison_report = _load_comparison_report()
    best_model_name = comparison_report["best_model_name"]
    print(f"Tuning {best_model_name} with Optuna ({n_trials} trials)...")

    X_train, X_test, y_train, y_test = prepare_train_test()
    preprocessor = build_preprocessing_pipeline()
    X_train_t = preprocessor.fit_transform(X_train, y_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names = get_feature_names(preprocessor)
    X_train_t = pd.DataFrame(X_train_t, columns=feature_names)
    X_test_t = pd.DataFrame(X_test_t, columns=feature_names)
    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_jobs = 1 if best_model_name == "CatBoost" else -1

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, best_model_name)
        model = build_model(best_model_name, params, scale_pos_weight=scale_pos_weight)
        scores = cross_val_score(model, X_train_t, y_train, cv=cv, scoring="roc_auc", n_jobs=n_jobs)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", study_name=f"tune_{best_model_name}")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = suggest_params(study.best_trial, best_model_name)
    tuned_model = build_model(best_model_name, best_params, scale_pos_weight=scale_pos_weight)
    tuned_model.fit(X_train_t, y_train)
    tuned_test_metrics = evaluate(tuned_model, X_test_t, y_test)

    tuning_report = {
        "model_name": best_model_name,
        "n_trials": n_trials,
        "best_cv_roc_auc": study.best_value,
        "best_params": study.best_trial.params,
        "held_out_test_metrics_after_tuning": tuned_test_metrics,
        "baseline_test_metrics": comparison_report["results"][best_model_name],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(ARTIFACTS_DIR / "tuning_results.json", "w") as f:
        json.dump(tuning_report, f, indent=2)

    print(f"Best CV ROC-AUC: {study.best_value:.4f}")
    print(f"Held-out test ROC-AUC after tuning: {tuned_test_metrics['roc_auc']:.4f}")

    _refit_on_full_dataset(best_model_name, best_params, scale_pos_weight, tuned_test_metrics, study.best_value)
    return tuning_report


def _refit_on_full_dataset(model_name: str, best_params: dict, scale_pos_weight: float,
                            held_out_metrics: dict, cv_roc_auc: float) -> None:
    """Refits preprocessor + model on 100% of the data for the artifact that actually ships."""
    df_full = load_raw_dataset()
    y_full = df_full[TARGET].map({"Yes": 1, "No": 0})
    X_full = df_full.drop(columns=[c for c in RAW_DROP_COLUMNS + [TARGET] if c in df_full.columns])

    final_preprocessor = build_preprocessing_pipeline()
    X_full_t = final_preprocessor.fit_transform(X_full, y_full)
    feature_names = get_feature_names(final_preprocessor)
    X_full_t = pd.DataFrame(X_full_t, columns=feature_names)

    final_model = build_model(model_name, best_params, scale_pos_weight=scale_pos_weight)
    final_model.fit(X_full_t, y_full)

    joblib.dump(final_model, ARTIFACTS_DIR / "model.pkl")
    joblib.dump(final_preprocessor, ARTIFACTS_DIR / "preprocessor.pkl")

    # Small persisted background sample so the API can build a SHAP explainer at startup
    # without needing the raw training CSV inside the serving container.
    background_df = X_full_t.sample(n=min(100, len(X_full_t)), random_state=42)
    background_df.to_csv(ARTIFACTS_DIR / "shap_background.csv", index=False)

    metadata = {
        "model_name": model_name,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_training_rows": int(len(X_full)),
        "feature_names": feature_names,
        "held_out_test_metrics": held_out_metrics,
        "cv_roc_auc": cv_roc_auc,
        "hyperparameters": best_params,
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved final {model_name} model (trained on full dataset) to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    tune_best_model()
