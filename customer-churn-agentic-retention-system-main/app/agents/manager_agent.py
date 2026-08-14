"""Agent 4: Manager Agent — orchestrates Churn Analysis -> Retrieval -> Recommendation
and aggregates the final response returned by POST /recommend."""
from app.agents.base import BaseAgent
from app.agents.churn_analysis_agent import ChurnAnalysisAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.retrieval_agent import RetrievalAgent
from app.services.prediction_service import PredictionResult


class ManagerAgent(BaseAgent):
    name = "ManagerAgent"

    def __init__(self, churn_agent: ChurnAnalysisAgent, retrieval_agent: RetrievalAgent,
                 recommendation_agent: RecommendationAgent):
        self.churn_agent = churn_agent
        self.retrieval_agent = retrieval_agent
        self.recommendation_agent = recommendation_agent

    def run(self, customer_profile: dict, prediction: PredictionResult, shap_factors: list[dict]) -> dict:
        churn_analysis = self.churn_agent.run(prediction, shap_factors)
        retrieval_result = self.retrieval_agent.run(customer_profile, churn_analysis)
        recommendation = self.recommendation_agent.run(
            customer_profile, churn_analysis, retrieval_result["documents"]
        )

        return {
            "risk_level": churn_analysis["risk_level"],
            "churn_analysis": {
                "risk_level": churn_analysis["risk_level"],
                "churn_probability": churn_analysis["churn_probability"],
                "contributing_factors": churn_analysis["contributing_factors"],
                "reasoning": churn_analysis["reasoning"],
            },
            "retrieved_context": retrieval_result["documents"],
            "recommendation": recommendation,
            "business_impact": recommendation["estimated_impact"],
        }
