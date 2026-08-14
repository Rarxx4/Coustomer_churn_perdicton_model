"""FastAPI application entrypoint. Run with: uvicorn app.main:app --reload"""
import logging
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from app.agents.churn_analysis_agent import ChurnAnalysisAgent
from app.agents.manager_agent import ManagerAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.retrieval_agent import RetrievalAgent
from app.api.routes import health, predict, recommend
from app.config import get_settings
from app.services.explanation_service import ExplanationService
from app.services.prediction_service import PredictionService
from app.services.rag_service import RagService
from app.utils.logging import configure_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.settings = settings

    logger.info("Loading prediction service (model + preprocessor)...")
    prediction_service = PredictionService(settings)
    app.state.prediction_service = prediction_service

    logger.info("Building SHAP explainer from persisted background sample...")
    background_df = pd.read_csv(settings.artifacts_dir / "shap_background.csv")
    app.state.explanation_service = ExplanationService(
        prediction_service.model, background_df, top_n=settings.shap_top_n_factors
    )

    vector_store_ready = settings.vector_store_dir.exists() and any(settings.vector_store_dir.iterdir())
    if vector_store_ready:
        logger.info("Loading RAG vector store from %s...", settings.vector_store_dir)
        app.state.rag_service = RagService(settings)
        churn_agent = ChurnAnalysisAgent(settings.low_risk_threshold, settings.high_risk_threshold)
        retrieval_agent = RetrievalAgent(app.state.rag_service)
        recommendation_agent = RecommendationAgent(settings.groq_api_key, settings.groq_model_name)
        app.state.manager_agent = ManagerAgent(churn_agent, retrieval_agent, recommendation_agent)
    else:
        logger.warning(
            "Vector store not found at %s — /recommend will return 503 until "
            "scripts/build_vector_store.py has been run.", settings.vector_store_dir,
        )
        app.state.rag_service = None
        app.state.manager_agent = None

    logger.info("Startup complete.")
    yield
    logger.info("Shutting down.")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        description="ML-powered churn prediction with SHAP explainability and a multi-agent, "
                     "RAG-based retention recommendation system.",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(recommend.router)

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse(url="/docs")

    return app


app = create_app()
