"""POST /recommend — runs the full Churn Analysis -> Retrieval -> Recommendation agent
pipeline (via the Manager Agent) and returns its aggregated response."""
import logging

from fastapi import APIRouter, Depends, HTTPException

from app.agents.manager_agent import ManagerAgent
from app.api.deps import get_explanation_service, get_manager_agent, get_prediction_service
from app.schemas.customer import CustomerInput
from app.schemas.recommendation import (
    ChurnAnalysis,
    ManagerAgentResponse,
    RecommendationDetail,
    RetrievedDocument,
)
from app.services.explanation_service import ExplanationService
from app.services.prediction_service import PredictionService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["recommendation"])


@router.post("/recommend", response_model=ManagerAgentResponse)
def recommend(
    customer: CustomerInput,
    prediction_service: PredictionService = Depends(get_prediction_service),
    explanation_service: ExplanationService = Depends(get_explanation_service),
    manager_agent: ManagerAgent | None = Depends(get_manager_agent),
):
    if manager_agent is None:
        raise HTTPException(
            status_code=503,
            detail="Retention agent pipeline is unavailable — the RAG vector store has not been "
                   "built yet. Run scripts/build_vector_store.py and restart the API.",
        )

    result = prediction_service.predict_one(customer)
    shap_factors = explanation_service.explain(result.processed_row)
    aggregated = manager_agent.run(customer.to_raw_dict(), result, shap_factors)

    return ManagerAgentResponse(
        risk_level=aggregated["risk_level"],
        churn_analysis=ChurnAnalysis(**aggregated["churn_analysis"]),
        retrieved_context=[RetrievedDocument(**doc) for doc in aggregated["retrieved_context"]],
        recommendation=RecommendationDetail(**aggregated["recommendation"]),
        business_impact=aggregated["business_impact"],
    )
