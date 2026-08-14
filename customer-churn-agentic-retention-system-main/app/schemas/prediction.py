"""Response schemas for /predict and /predict-batch."""
from typing import Literal, Optional

from pydantic import BaseModel

RiskLevel = Literal["Low", "Medium", "High"]


class ShapFactor(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    human_readable: str


class ExplanationResponse(BaseModel):
    top_factors: list[ShapFactor]
    summary: str


class PredictionResponse(BaseModel):
    customer_id: Optional[str] = None
    churn_probability: float
    prediction: Literal["Churn", "No Churn"]
    risk_level: RiskLevel
    explanation: ExplanationResponse


class BatchPredictionRow(BaseModel):
    row_index: int
    customer_id: Optional[str] = None
    churn_probability: float
    prediction: Literal["Churn", "No Churn"]
    risk_level: RiskLevel


class BatchSummary(BaseModel):
    total_customers: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    average_churn_probability: float


class BatchPredictionResponse(BaseModel):
    summary: BatchSummary
    predictions: list[BatchPredictionRow]
