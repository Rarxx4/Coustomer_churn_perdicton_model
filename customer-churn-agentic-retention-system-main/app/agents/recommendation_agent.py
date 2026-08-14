"""Agent 3: Recommendation Agent — synthesizes a personalized retention strategy from the
risk analysis + retrieved knowledge-base tactics.

Uses Groq's LLM when GROQ_API_KEY is configured, for richer natural-language reasoning.
Falls back to deterministic template synthesis (built directly from retrieved documents)
when no key is set, or if the LLM call fails — the endpoint always returns the same shape
either way, and the project is fully demoable without any API key.
"""
import logging

from app.agents.base import BaseAgent

logger = logging.getLogger(__name__)

_IMPACT_BY_RISK = {
    "High": "Estimated 15-25% reduction in churn probability if actioned within 7 days.",
    "Medium": "Estimated 8-15% reduction in churn probability with proactive engagement.",
    "Low": "Low urgency; retention actions are precautionary, estimated <5% incremental impact.",
}


class RecommendationAgent(BaseAgent):
    name = "RecommendationAgent"

    def __init__(self, groq_api_key: str | None, groq_model_name: str):
        self.llm = None
        if groq_api_key:
            from langchain_groq import ChatGroq

            self.llm = ChatGroq(api_key=groq_api_key, model=groq_model_name, temperature=0.2)

    def run(self, customer_profile: dict, churn_analysis: dict, retrieved_documents: list[dict]) -> dict:
        if self.llm is not None:
            try:
                return self._synthesize_with_llm(customer_profile, churn_analysis, retrieved_documents)
            except Exception:
                logger.exception("Groq synthesis failed, falling back to template synthesis")
        return self._synthesize_with_template(churn_analysis, retrieved_documents)

    def _synthesize_with_llm(self, customer_profile: dict, churn_analysis: dict,
                              retrieved_documents: list[dict]) -> dict:
        from langchain_core.prompts import ChatPromptTemplate

        context = "\n\n".join(doc["content"] for doc in retrieved_documents)
        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a customer retention strategist. Given a customer's churn risk analysis and "
             "retrieved retention playbook excerpts, respond with 2-4 concrete recommended actions "
             "followed by one short paragraph of business rationale. Be specific to this customer, "
             "not generic."),
            ("human",
             "Customer profile: {profile}\nChurn risk: {risk_level} ({probability:.0%})\n"
             "Key factors: {factors}\nRetrieved playbook context:\n{context}"),
        ])
        chain = prompt | self.llm
        response = chain.invoke({
            "profile": customer_profile,
            "risk_level": churn_analysis["risk_level"],
            "probability": churn_analysis["churn_probability"],
            "factors": ", ".join(churn_analysis["contributing_factors"]) or "none identified",
            "context": context or "No specific playbook matched; use general retention best practice.",
        })
        text = response.content
        return {
            "recommended_actions": self._extract_actions(text),
            "business_rationale": text,
            "estimated_impact": _IMPACT_BY_RISK.get(churn_analysis["risk_level"], "Impact varies by segment."),
            "synthesized_by": "llm",
        }

    @staticmethod
    def _extract_actions(text: str) -> list[str]:
        lines = [line.strip("-* \t") for line in text.splitlines() if line.strip()]
        bullet_like = [line for line in lines if len(line) < 200][:4]
        return bullet_like or [text[:200]]

    def _synthesize_with_template(self, churn_analysis: dict, retrieved_documents: list[dict]) -> dict:
        actions = []
        for doc in retrieved_documents[:3]:
            body_lines = [
                line.strip() for line in doc["content"].strip().splitlines()
                if line.strip() and not line.strip().startswith("#")
            ]
            if body_lines:
                actions.append(" ".join(body_lines)[:220].rstrip() + "...")
        if not actions:
            actions = ["Schedule a personalized outreach call to understand the customer's concerns."]

        rationale = (
            f"This customer is {churn_analysis['risk_level'].lower()} risk "
            f"({churn_analysis['churn_probability']:.0%} predicted churn probability), driven mainly by: "
            f"{', '.join(churn_analysis['contributing_factors']) or 'no single dominant factor'}. "
            "The actions above are the closest-matching tactics retrieved from the retention "
            "knowledge base for this customer's profile and risk drivers."
        )
        return {
            "recommended_actions": actions,
            "business_rationale": rationale,
            "estimated_impact": _IMPACT_BY_RISK.get(churn_analysis["risk_level"], "Impact varies by segment."),
            "synthesized_by": "template",
        }
