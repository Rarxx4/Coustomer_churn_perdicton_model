"""Dependency-injection providers. Services/agents are constructed once in app.main's
lifespan and stored on app.state; these functions just hand them to route handlers."""
from fastapi import Request

from app.agents.manager_agent import ManagerAgent
from app.services.explanation_service import ExplanationService
from app.services.prediction_service import PredictionService
from app.services.rag_service import RagService


def get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def get_explanation_service(request: Request) -> ExplanationService:
    return request.app.state.explanation_service


def get_rag_service(request: Request) -> RagService | None:
    return request.app.state.rag_service


def get_manager_agent(request: Request) -> ManagerAgent | None:
    return request.app.state.manager_agent
