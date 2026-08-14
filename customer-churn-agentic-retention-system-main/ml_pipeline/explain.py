"""Phase 2: generates global SHAP explanations (summary/importance/dependence plots)
for the final shipped model, saved to artifacts/shap/.

Run standalone: python -m ml_pipeline.explain
Requires artifacts/model.pkl, preprocessor.pkl, metadata.json (run tune.py first).
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from ml_pipeline.data_loader import load_raw_dataset
from ml_pipeline.preprocessing import RAW_DROP_COLUMNS, TARGET

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
SHAP_DIR = ARTIFACTS_DIR / "shap"


def _binary_shap_values(shap_values) -> np.ndarray:
    """Normalizes shap.Explainer output to a 2D (n_samples, n_features) array for the
    positive (churn) class, regardless of whether the explainer returned a 3D array
    (multi-class-style output some tree explainers produce for binary classifiers)."""
    values = shap_values.values
    if values.ndim == 3:
        values = values[:, :, 1]
    return values


def generate_global_explanations(sample_size: int = 500) -> None:
    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(ARTIFACTS_DIR / "model.pkl")
    preprocessor = joblib.load(ARTIFACTS_DIR / "preprocessor.pkl")
    with open(ARTIFACTS_DIR / "metadata.json") as f:
        metadata = json.load(f)
    feature_names = metadata["feature_names"]

    df = load_raw_dataset()
    X = df.drop(columns=[c for c in RAW_DROP_COLUMNS + [TARGET] if c in df.columns])
    if len(X) > sample_size:
        X = X.sample(sample_size, random_state=42)

    X_t = preprocessor.transform(X)
    X_df = pd.DataFrame(X_t, columns=feature_names)

    explainer = shap.Explainer(model, X_df)
    shap_values = explainer(X_df)
    values = _binary_shap_values(shap_values)

    plt.figure()
    shap.summary_plot(values, X_df, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "summary_plot.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(values, X_df, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(SHAP_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:3]
    for idx in top_idx:
        feat = feature_names[idx]
        plt.figure()
        shap.dependence_plot(feat, values, X_df, show=False)
        plt.tight_layout()
        safe_name = feat.replace("/", "_").replace(" ", "_")
        plt.savefig(SHAP_DIR / f"dependence_{safe_name}.png", dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved SHAP global explanations to {SHAP_DIR}")


if __name__ == "__main__":
    generate_global_explanations()
