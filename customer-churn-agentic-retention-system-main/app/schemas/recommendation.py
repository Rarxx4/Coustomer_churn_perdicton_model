"""Response schemas for /recommend — the Manager Agent's aggregated output."""
from typing import Literal

from pydantic import BaseModel

from app.schemas.prediction import RiskLevel


class RetrievedDocument(BaseModel):
    source: str
    content: str
    relevance_score: float


class ChurnAnalysis(BaseModel):
    risk_level: RiskLevel
    churn_probability: float
    contributing_factors: list[str]
    reasoning: str


class RecommendationDetail(BaseModel):
    recommended_actions: list[str]
    business_rationale: str
    estimated_impact: str
    synthesized_by: Literal["llm", "template"]


class ManagerAgentResponse(BaseModel):
    risk_level: RiskLevel
    churn_analysis: ChurnAnalysis
    retrieved_context: list[RetrievedDocument]
    recommendation: RecommendationDetail
    business_impact: str
