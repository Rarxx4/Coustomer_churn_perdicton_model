"""Model registry shared by the baseline comparison (train.py) and tuning (tune.py) stages."""
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

MODEL_NAMES = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]


def build_default_models(scale_pos_weight: float) -> dict:
    """One reasonable, untuned config per model family — the Phase 1 comparison baseline."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.9,
            eval_metric="logloss", scale_pos_weight=scale_pos_weight, random_state=42, n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, max_depth=-1, learning_rate=0.1, subsample=0.9, subsample_freq=1,
            class_weight="balanced", random_state=42, n_jobs=-1, verbosity=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.1, subsample=0.9,
            auto_class_weights="Balanced", random_state=42, verbose=False,
        ),
    }


def suggest_params(trial, model_name: str) -> dict:
    """Optuna search space per model family, covering the hyperparameters the spec calls out:
    n_estimators, max_depth, learning_rate, subsample, and a regularization term."""
    if model_name == "LogisticRegression":
        return {
            "C": trial.suggest_float("C", 1e-3, 10.0, log=True),
            "penalty": "l2", "max_iter": 2000, "class_weight": "balanced", "random_state": 42,
        }
    if model_name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 25),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "class_weight": "balanced", "random_state": 42, "n_jobs": -1,
        }
    if model_name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "eval_metric": "logloss", "random_state": 42, "n_jobs": -1,
        }
    if model_name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "class_weight": "balanced", "random_state": 42, "n_jobs": -1, "verbosity": -1,
        }
    if model_name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 100, 600, step=50),
            "depth": trial.suggest_int("depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
            "auto_class_weights": "Balanced", "random_state": 42, "verbose": False,
        }
    raise ValueError(f"Unknown model name: {model_name}")


def build_model(model_name: str, params: dict, scale_pos_weight: float | None = None):
    """Instantiates a fresh, unfit model of the given family from a params dict."""
    params = dict(params)
    if model_name == "LogisticRegression":
        return LogisticRegression(**params)
    if model_name == "RandomForest":
        return RandomForestClassifier(**params)
    if model_name == "XGBoost":
        if scale_pos_weight is not None:
            params.setdefault("scale_pos_weight", scale_pos_weight)
        return XGBClassifier(**params)
    if model_name == "LightGBM":
        return LGBMClassifier(**params)
    if model_name == "CatBoost":
        return CatBoostClassifier(**params)
    raise ValueError(f"Unknown model name: {model_name}")
