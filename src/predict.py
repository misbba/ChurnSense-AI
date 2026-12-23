"""
Customer Churn Prediction and Risk Scoring Service (Phase 1 Architecture Stub).

Planned Responsibilities:
- Load serialized preprocessor and best-performing model artifacts from `models/`.
- Validate incoming single-customer dictionaries or batch DataFrames against
  expected feature schemas.
- Return binary churn predictions (Churn / Retain) alongside calibrated churn
  probability scores.
- Classify customers into retention risk tiers (e.g., Low Risk, Medium Risk, High Risk)
  and surface key risk factors for dashboard consumption.
"""

from pathlib import Path
from typing import Any


def load_artifacts(models_dir: Path) -> Any:
    """Load persisted model and preprocessing pipeline artifacts (planned)."""
    raise NotImplementedError("Prediction service will be implemented in a later phase.")


def classify_risk_level(churn_probability: float) -> str:
    """Map churn probability to a customer risk tier (planned)."""
    raise NotImplementedError("Prediction service will be implemented in a later phase.")


def predict_churn(customer_data: dict[str, Any], models_dir: Path) -> dict[str, Any]:
    """Predict churn label, probability, and risk classification for a customer (planned)."""
    raise NotImplementedError("Prediction service will be implemented in a later phase.")
