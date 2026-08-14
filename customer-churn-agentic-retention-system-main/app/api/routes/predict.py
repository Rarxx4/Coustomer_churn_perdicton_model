"""POST /predict and POST /predict-batch."""
import io
import logging

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.deps import get_explanation_service, get_prediction_service
from app.config import Settings, get_settings
from app.schemas.customer import CustomerInput
from app.schemas.prediction import (
    BatchPredictionResponse,
    BatchPredictionRow,
    BatchSummary,
    ExplanationResponse,
    PredictionResponse,
    ShapFactor,
)
from app.services.explanation_service import ExplanationService
from app.services.prediction_service import PredictionService, risk_level_from_probability

logger = logging.getLogger(__name__)
router = APIRouter(tags=["prediction"])

REQUIRED_BATCH_COLUMNS = {
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges",
}


@router.post("/predict", response_model=PredictionResponse)
def predict(
    customer: CustomerInput,
    prediction_service: PredictionService = Depends(get_prediction_service),
    explanation_service: ExplanationService = Depends(get_explanation_service),
    settings: Settings = Depends(get_settings),
):
    result = prediction_service.predict_one(customer)
    factors = explanation_service.explain(result.processed_row)
    risk_level = risk_level_from_probability(
        result.churn_probability, settings.low_risk_threshold, settings.high_risk_threshold
    )
    summary = (
        f"Customer Churn Probability: {result.churn_probability:.0%}. Risk Level: {risk_level}. "
        f"Reasons: " + "; ".join(factor["human_readable"] for factor in factors)
    )
    return PredictionResponse(
        customer_id=customer.customer_id,
        churn_probability=result.churn_probability,
        prediction=result.prediction_label,
        risk_level=risk_level,
        explanation=ExplanationResponse(
            top_factors=[ShapFactor(**factor) for factor in factors],
            summary=summary,
        ),
    )


@router.post("/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(...),
    prediction_service: PredictionService = Depends(get_prediction_service),
    settings: Settings = Depends(get_settings),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    missing = REQUIRED_BATCH_COLUMNS - set(df.columns)
    if missing:
        raise HTTPException(status_code=422, detail=f"CSV is missing required columns: {sorted(missing)}")

    customer_ids = df["customerID"] if "customerID" in df.columns else None
    df_for_model = df.drop(columns=[c for c in ["customerID", "Churn"] if c in df.columns])

    results = prediction_service.predict_batch(df_for_model)

    rows = []
    for i, result in enumerate(results):
        risk_level = risk_level_from_probability(
            result.churn_probability, settings.low_risk_threshold, settings.high_risk_threshold
        )
        rows.append(BatchPredictionRow(
            row_index=i,
            customer_id=str(customer_ids.iloc[i]) if customer_ids is not None else None,
            churn_probability=result.churn_probability,
            prediction=result.prediction_label,
            risk_level=risk_level,
        ))

    probabilities = [row.churn_probability for row in rows]
    summary = BatchSummary(
        total_customers=len(rows),
        high_risk_count=sum(1 for row in rows if row.risk_level == "High"),
        medium_risk_count=sum(1 for row in rows if row.risk_level == "Medium"),
        low_risk_count=sum(1 for row in rows if row.risk_level == "Low"),
        average_churn_probability=(sum(probabilities) / len(probabilities)) if probabilities else 0.0,
    )
    return BatchPredictionResponse(summary=summary, predictions=rows)
