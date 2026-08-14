"""Loads the trained model + preprocessor once and serves predictions (Phase 3)."""
import json

import joblib
import pandas as pd

from app.config import Settings
from app.schemas.customer import CustomerInput


def risk_level_from_probability(probability: float, low_threshold: float, high_threshold: float) -> str:
    if probability >= high_threshold:
        return "High"
    if probability >= low_threshold:
        return "Medium"
    return "Low"


class PredictionResult:
    def __init__(self, churn_probability: float, prediction_label: str, processed_row: pd.DataFrame):
        self.churn_probability = churn_probability
        self.prediction_label = prediction_label
        self.processed_row = processed_row  # single-row transformed feature DataFrame, for SHAP


class PredictionService:
    def __init__(self, settings: Settings):
        self.model = joblib.load(settings.model_path)
        self.preprocessor = joblib.load(settings.preprocessor_path)
        with open(settings.metadata_path) as f:
            self.metadata = json.load(f)
        self.feature_names: list[str] = self.metadata["feature_names"]

    def _transform(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        transformed = self.preprocessor.transform(raw_df)
        return pd.DataFrame(transformed, columns=self.feature_names)

    def predict_one(self, customer: CustomerInput) -> PredictionResult:
        raw_df = pd.DataFrame([customer.to_raw_dict()])
        row = self._transform(raw_df)
        probability = float(self.model.predict_proba(row)[0][1])
        label = "Churn" if probability >= 0.5 else "No Churn"
        return PredictionResult(probability, label, row)

    def predict_batch(self, raw_df: pd.DataFrame) -> list[PredictionResult]:
        transformed_df = self._transform(raw_df)
        probabilities = self.model.predict_proba(transformed_df)[:, 1]
        results = []
        for i, probability in enumerate(probabilities):
            label = "Churn" if probability >= 0.5 else "No Churn"
            results.append(PredictionResult(float(probability), label, transformed_df.iloc[[i]]))
        return results
