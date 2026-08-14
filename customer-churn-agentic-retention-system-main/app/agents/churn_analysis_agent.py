"""Agent 1: Churn Analysis Agent — turns a raw prediction + SHAP factors into a risk
classification with plain-language reasoning."""
from app.agents.base import BaseAgent
from app.services.prediction_service import PredictionResult, risk_level_from_probability


class ChurnAnalysisAgent(BaseAgent):
    name = "ChurnAnalysisAgent"

    def __init__(self, low_threshold: float, high_threshold: float):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def run(self, prediction: PredictionResult, shap_factors: list[dict]) -> dict:
        risk_level = risk_level_from_probability(
            prediction.churn_probability, self.low_threshold, self.high_threshold
        )
        contributing_factors = [factor["human_readable"] for factor in shap_factors]
        reasoning = (
            f"Predicted churn probability is {prediction.churn_probability:.1%}, "
            f"classified as {risk_level} risk. "
            + (" ".join(contributing_factors) if contributing_factors else "No dominant risk factors identified.")
        )
        return {
            "risk_level": risk_level,
            "churn_probability": prediction.churn_probability,
            "contributing_factors": contributing_factors,
            "reasoning": reasoning,
            "shap_factors": shap_factors,
        }
