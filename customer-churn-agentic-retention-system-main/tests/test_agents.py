import pandas as pd

from app.agents.churn_analysis_agent import ChurnAnalysisAgent
from app.agents.manager_agent import ManagerAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.retrieval_agent import RetrievalAgent
from app.services.prediction_service import PredictionResult


class FakeRagService:
    def search(self, query, k=None):
        return [
            {"content": "Offer annual contract discount.\nLocks the customer in for 12 months.",
             "source": "crm_playbooks", "relevance_score": 0.9},
            {"content": "Bundle add-on services to increase stickiness.",
             "source": "telecom_retention", "relevance_score": 0.7},
        ]


def make_prediction(probability: float) -> PredictionResult:
    row = pd.DataFrame([{"tenure": 1.0}])
    label = "Churn" if probability >= 0.5 else "No Churn"
    return PredictionResult(probability, label, row)


def test_churn_analysis_agent_buckets_risk_correctly():
    agent = ChurnAnalysisAgent(low_threshold=0.3, high_threshold=0.6)

    high = agent.run(make_prediction(0.85), [{"human_readable": "High monthly charges is increasing risk"}])
    assert high["risk_level"] == "High"

    medium = agent.run(make_prediction(0.45), [])
    assert medium["risk_level"] == "Medium"

    low = agent.run(make_prediction(0.1), [])
    assert low["risk_level"] == "Low"


def test_retrieval_agent_builds_query_and_ranks_by_relevance():
    agent = RetrievalAgent(FakeRagService())
    churn_analysis = {"risk_level": "High", "contributing_factors": ["tenure is low"]}

    result = agent.run({"Contract": "Month-to-month", "InternetService": "Fiber optic"}, churn_analysis)

    assert "Month-to-month" in result["query"]
    assert "High" in result["query"]
    assert len(result["documents"]) == 2
    assert result["documents"][0]["relevance_score"] >= result["documents"][1]["relevance_score"]


def test_recommendation_agent_template_fallback_without_api_key():
    agent = RecommendationAgent(groq_api_key=None, groq_model_name="unused")
    assert agent.llm is None

    churn_analysis = {
        "risk_level": "High",
        "churn_probability": 0.85,
        "contributing_factors": ["High monthly charges is increasing risk"],
    }
    docs = [{"content": "Offer annual contract discount.\nDetails.", "source": "crm_playbooks",
             "relevance_score": 0.9}]

    result = agent.run({"Contract": "Month-to-month"}, churn_analysis, docs)

    assert result["synthesized_by"] == "template"
    assert len(result["recommended_actions"]) >= 1
    assert "High" in result["business_rationale"]
    assert result["estimated_impact"]


def test_manager_agent_aggregates_all_three_sub_agents():
    churn_agent = ChurnAnalysisAgent(low_threshold=0.3, high_threshold=0.6)
    retrieval_agent = RetrievalAgent(FakeRagService())
    recommendation_agent = RecommendationAgent(groq_api_key=None, groq_model_name="unused")
    manager = ManagerAgent(churn_agent, retrieval_agent, recommendation_agent)

    prediction = make_prediction(0.72)
    shap_factors = [{"human_readable": "High monthly charges is increasing this customer's churn risk"}]

    result = manager.run(
        {"Contract": "Month-to-month", "InternetService": "Fiber optic"}, prediction, shap_factors
    )

    assert result["risk_level"] == "High"
    assert result["churn_analysis"]["churn_probability"] == 0.72
    assert len(result["retrieved_context"]) == 2
    assert result["recommendation"]["synthesized_by"] == "template"
    assert result["business_impact"]
