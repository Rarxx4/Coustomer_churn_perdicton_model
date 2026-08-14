from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(request: Request):
    state = request.app.state
    return {
        "status": "healthy",
        "model_loaded": getattr(state, "prediction_service", None) is not None,
        "vector_store_loaded": getattr(state, "rag_service", None) is not None,
    }
