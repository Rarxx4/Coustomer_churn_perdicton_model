"""Reusable feature engineering + preprocessing pipeline, shared by training and the API.

Produces a single sklearn Pipeline (feature engineering -> ColumnTransformer) that is
fit once during training and persisted to artifacts/preprocessor.pkl, then loaded
as-is at inference time so training and serving never drift apart.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
RAW_DROP_COLUMNS = ["customerID"]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend", "NumActiveServices"]

CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod", "TenureGroup",
]

_SERVICE_COLUMNS = [
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
_NEGATIVE_SERVICE_VALUES = {"No", "No internet service", "No phone service"}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Cleans raw Telco columns and derives interaction/domain features.

    - TotalCharges: coerced to numeric (the raw dataset has blank strings for new customers).
    - AvgMonthlySpend: TotalCharges / tenure, a feature-interaction term.
    - NumActiveServices: count of subscribed add-on services, a strong bundling/stickiness signal.
    - TenureGroup: bucketed tenure, lets tree models split on lifecycle stage directly.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        safe_tenure = df["tenure"].replace(0, 1)
        df["AvgMonthlySpend"] = df["TotalCharges"] / safe_tenure

        df["NumActiveServices"] = df[_SERVICE_COLUMNS].apply(
            lambda row: sum(v not in _NEGATIVE_SERVICE_VALUES for v in row), axis=1
        )

        df["TenureGroup"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72, np.inf],
            labels=["0-12", "12-24", "24-48", "48-72", "72+"],
        ).astype(str)

        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

        return df


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips numeric columns to the [lower, upper] percentile range learned at fit time."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(X, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        # Clipping doesn't add/remove/rename columns — pass the names straight through.
        # Required so ColumnTransformer.get_feature_names_out() can walk this sub-pipeline.
        if input_features is None:
            input_features = [f"x{i}" for i in range(len(self.lower_bounds_))]
        return np.asarray(input_features, dtype=object)


def build_preprocessing_pipeline() -> Pipeline:
    """Builds the full feature-engineering + ColumnTransformer pipeline (unfit)."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("winsorize", Winsorizer()),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    column_transform = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline(steps=[
        ("feature_engineering", FeatureEngineer()),
        ("column_transform", column_transform),
    ])


def get_feature_names(fitted_pipeline: Pipeline) -> list:
    return fitted_pipeline.named_steps["column_transform"].get_feature_names_out().tolist()
