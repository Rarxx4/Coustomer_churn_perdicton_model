"""Integration tests against the real trained artifacts. Run ml_pipeline/train.py +
ml_pipeline/tune.py first (see README) so artifacts/model.pkl etc. exist."""
import pytest

from app.config import get_settings
from app.schemas.customer import CustomerInput
from app.services.prediction_service import PredictionService, risk_level_from_probability

SAMPLE_CUSTOMER = CustomerInput(
    gender="Female", SeniorCitizen=0, Partner="Yes", Dependents="No", tenure=2,
    PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
    OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No", TechSupport="No",
    StreamingTV="No", StreamingMovies="No", Contract="Month-to-month",
    PaperlessBilling="Yes", PaymentMethod="Electronic check",
    MonthlyCharges=85.5, TotalCharges=171.0,
)


@pytest.fixture(scope="module")
def prediction_service():
    settings = get_settings()
    if not settings.model_path.exists():
        pytest.skip("artifacts/model.pkl not found — run the ml_pipeline train/tune scripts first.")
    return PredictionService(settings)


def test_predict_one_returns_valid_probability(prediction_service):
    result = prediction_service.predict_one(SAMPLE_CUSTOMER)
    assert 0.0 <= result.churn_probability <= 1.0
    assert result.prediction_label in {"Churn", "No Churn"}
    assert result.processed_row.shape[0] == 1


def test_risk_level_thresholds():
    assert risk_level_from_probability(0.1, 0.3, 0.6) == "Low"
    assert risk_level_from_probability(0.45, 0.3, 0.6) == "Medium"
    assert risk_level_from_probability(0.9, 0.3, 0.6) == "High"
