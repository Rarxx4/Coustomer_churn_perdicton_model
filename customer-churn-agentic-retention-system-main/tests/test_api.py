"""End-to-end API tests against the real trained artifacts + vector store. Run the
ml_pipeline scripts and scripts/build_vector_store.py first (see README)."""
import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app

SAMPLE_CUSTOMER = {
    "customer_id": "TEST-001",
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.5, "TotalCharges": 171.0,
}

BATCH_CSV = (
    "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,"
    "InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
    "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges\n"
    "C1,Female,0,Yes,No,2,Yes,No,Fiber optic,No,No,No,No,No,No,Month-to-month,Yes,Electronic check,85.5,171.0\n"
    "C2,Male,0,No,No,60,Yes,Yes,DSL,Yes,Yes,Yes,Yes,Yes,Yes,Two year,No,Mailed check,55.0,3200.0\n"
)


@pytest.fixture(scope="module")
def client():
    settings = get_settings()
    if not settings.model_path.exists():
        pytest.skip("artifacts/model.pkl not found — run the ml_pipeline train/tune scripts first.")
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


def test_predict_endpoint_returns_valid_shape(client):
    response = client.post("/predict", json=SAMPLE_CUSTOMER)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert body["prediction"] in {"Churn", "No Churn"}
    assert len(body["explanation"]["top_factors"]) > 0
    assert body["explanation"]["summary"]


def test_predict_endpoint_rejects_invalid_input(client):
    bad_customer = {**SAMPLE_CUSTOMER, "tenure": -5}
    response = client.post("/predict", json=bad_customer)
    assert response.status_code == 422


def test_predict_batch_endpoint(client):
    files = {"file": ("customers.csv", BATCH_CSV, "text/csv")}
    response = client.post("/predict-batch", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["summary"]["total_customers"] == 2
    assert len(body["predictions"]) == 2


def test_predict_batch_rejects_non_csv(client):
    files = {"file": ("customers.txt", "not a csv", "text/plain")}
    response = client.post("/predict-batch", files=files)
    assert response.status_code == 400


def test_recommend_endpoint_returns_manager_agent_response(client):
    response = client.post("/recommend", json=SAMPLE_CUSTOMER)
    if response.status_code == 503:
        pytest.skip("Vector store not built — run scripts/build_vector_store.py first.")
    assert response.status_code == 200
    body = response.json()
    assert body["risk_level"] in {"Low", "Medium", "High"}
    assert "recommended_actions" in body["recommendation"]
    assert body["recommendation"]["synthesized_by"] in {"llm", "template"}
    assert len(body["retrieved_context"]) > 0
