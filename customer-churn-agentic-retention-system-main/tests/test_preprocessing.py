import numpy as np
import pandas as pd
import pytest

from ml_pipeline.preprocessing import FeatureEngineer, Winsorizer, build_preprocessing_pipeline


@pytest.fixture
def sample_raw_df():
    return pd.DataFrame({
        "gender": ["Female", "Male"],
        "SeniorCitizen": [0, 1],
        "Partner": ["Yes", "No"],
        "Dependents": ["No", "Yes"],
        "tenure": [0, 24],
        "PhoneService": ["Yes", "Yes"],
        "MultipleLines": ["No", "Yes"],
        "InternetService": ["Fiber optic", "DSL"],
        "OnlineSecurity": ["No", "Yes"],
        "OnlineBackup": ["No", "Yes"],
        "DeviceProtection": ["No", "No"],
        "TechSupport": ["No", "Yes"],
        "StreamingTV": ["No", "Yes"],
        "StreamingMovies": ["No", "No"],
        "Contract": ["Month-to-month", "Two year"],
        "PaperlessBilling": ["Yes", "No"],
        "PaymentMethod": ["Electronic check", "Mailed check"],
        "MonthlyCharges": [85.5, 45.0],
        "TotalCharges": [" ", "1080.0"],
    })


def test_feature_engineer_handles_blank_total_charges(sample_raw_df):
    engineered = FeatureEngineer().transform(sample_raw_df)
    assert pd.isna(engineered.loc[0, "TotalCharges"])
    assert engineered.loc[1, "TotalCharges"] == 1080.0


def test_feature_engineer_avoids_division_by_zero_tenure(sample_raw_df):
    engineered = FeatureEngineer().transform(sample_raw_df)
    # tenure=0 for row 0 must not produce inf/crash — should fall back to a safe divisor.
    assert np.isfinite(engineered.loc[0, "AvgMonthlySpend"]) or pd.isna(engineered.loc[0, "AvgMonthlySpend"])


def test_feature_engineer_counts_active_services(sample_raw_df):
    engineered = FeatureEngineer().transform(sample_raw_df)
    # Row 1 has PhoneService, MultipleLines, InternetService(DSL), OnlineSecurity, OnlineBackup,
    # TechSupport, StreamingTV all active -> 7.
    assert engineered.loc[1, "NumActiveServices"] == 7
    # Row 0 has only PhoneService "Yes" and InternetService "Fiber optic" (a real service, not "No").
    assert engineered.loc[0, "NumActiveServices"] == 2


def test_feature_engineer_buckets_tenure_group(sample_raw_df):
    engineered = FeatureEngineer().transform(sample_raw_df)
    assert engineered.loc[0, "TenureGroup"] == "0-12"
    assert engineered.loc[1, "TenureGroup"] == "12-24"


def test_winsorizer_clips_outliers():
    X = np.array([[1.0], [2.0], [3.0], [1000.0]])
    winsorizer = Winsorizer(lower=0.0, upper=0.75)
    winsorizer.fit(X)
    clipped = winsorizer.transform(X)
    assert clipped.max() < 1000.0


def test_build_preprocessing_pipeline_fit_transform(sample_raw_df):
    pipeline = build_preprocessing_pipeline()
    transformed = pipeline.fit_transform(sample_raw_df)
    assert transformed.shape[0] == 2
    feature_names = pipeline.named_steps["column_transform"].get_feature_names_out()
    assert transformed.shape[1] == len(feature_names)
    assert not np.isnan(transformed).any()
