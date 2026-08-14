"""Local SHAP explanations for a single prediction (Phase 2)."""
import re

import pandas as pd
import shap


def humanize_feature_name(raw_name: str) -> str:
    """'cat__Contract_Month-to-month' -> 'Contract: Month-to-month'; 'num__tenure' -> 'Tenure'."""
    name = raw_name.split("__", 1)[-1]
    if "_" in name:
        base, _, value = name.partition("_")
        base_words = re.sub(r"(?<!^)(?=[A-Z])", " ", base).strip()
        return f"{base_words}: {value}"
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", name).strip()
    return (words[0].upper() + words[1:]) if words else words


class ExplanationService:
    """Wraps a SHAP explainer built once at startup; turns a prediction into ranked,
    human-readable contributing factors (top_factors in the API contract)."""

    def __init__(self, model, background_df: pd.DataFrame, top_n: int = 3):
        self.explainer = shap.Explainer(model, background_df)
        self.top_n = top_n

    def explain(self, row_df: pd.DataFrame) -> list[dict]:
        shap_values = self.explainer(row_df)
        values = shap_values.values
        values = values[0, :, 1] if values.ndim == 3 else values[0]

        contributions = sorted(
            zip(row_df.columns, values), key=lambda pair: abs(pair[1]), reverse=True
        )[: self.top_n]

        factors = []
        for feature, value in contributions:
            direction = "increases_risk" if value > 0 else "decreases_risk"
            display_name = humanize_feature_name(feature)
            verb = "increasing" if direction == "increases_risk" else "reducing"
            factors.append({
                "feature": feature,
                "shap_value": float(value),
                "direction": direction,
                "human_readable": f"{display_name} is {verb} this customer's churn risk",
            })
        return factors
