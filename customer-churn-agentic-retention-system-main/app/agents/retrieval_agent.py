"""Agent 2: Retrieval Agent — builds a query from the churn analysis, searches the FAISS
knowledge base, and ranks results by relevance."""
from app.agents.base import BaseAgent
from app.services.rag_service import RagService


class RetrievalAgent(BaseAgent):
    name = "RetrievalAgent"

    def __init__(self, rag_service: RagService):
        self.rag_service = rag_service

    def _build_query(self, customer_profile: dict, churn_analysis: dict) -> str:
        parts = [
            f"Contract type: {customer_profile.get('Contract', 'unknown')}",
            f"Internet service: {customer_profile.get('InternetService', 'unknown')}",
            f"Risk level: {churn_analysis['risk_level']}",
        ]
        if churn_analysis.get("contributing_factors"):
            parts.append("Key factors: " + "; ".join(churn_analysis["contributing_factors"]))
        return ". ".join(parts)

    def run(self, customer_profile: dict, churn_analysis: dict) -> dict:
        query = self._build_query(customer_profile, churn_analysis)
        documents = self.rag_service.search(query)
        documents.sort(key=lambda doc: doc["relevance_score"], reverse=True)
        return {"query": query, "documents": documents}
