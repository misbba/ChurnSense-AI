"""
Customer Churn Prediction, Probability Scoring, and Risk Classification Service.

Implements Phase 5 inference logic using the already-trained best pipeline
(`models/best_model.pkl`) without retraining or modifying datasets/models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_BEST_MODEL_PATH = DEFAULT_MODELS_DIR / "best_model.pkl"

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_ALLOWED_VALUES: dict[str, set[str]] = {
    "gender": {"Male", "Female"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}


def load_artifacts(models_dir: Path = DEFAULT_MODELS_DIR) -> Any:
    """Load the saved best model pipeline from `models/best_model.pkl`."""
    best_model_path = models_dir / "best_model.pkl"
    return load_best_model(best_model_path)


def load_best_model(model_path: Path = DEFAULT_BEST_MODEL_PATH) -> Any:
    """Load a serialized Scikit-learn prediction pipeline via joblib."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model file not found: {model_path}")
    return joblib.load(model_path)


def validate_customer_input(customer_data: dict[str, Any]) -> pd.DataFrame:
    """
    Validate all 19 customer input features and return a single-row DataFrame
    with exact column names and data types expected by the training pipeline.
    """
    if not isinstance(customer_data, dict) or not customer_data:
        raise ValueError("Customer input must be a non-empty dictionary.")

    missing = [col for col in FEATURE_COLUMNS if col not in customer_data]
    if missing:
        raise ValueError(f"Missing required customer features: {missing}")

    cleaned: dict[str, Any] = {}

    # Validate numerical fields
    try:
        senior = int(customer_data["SeniorCitizen"])
    except (TypeError, ValueError) as exc:
        raise ValueError("SeniorCitizen must be an integer (0 or 1).") from exc
    if senior not in (0, 1):
        raise ValueError("SeniorCitizen must be either 0 or 1.")
    cleaned["SeniorCitizen"] = senior

    try:
        tenure = int(customer_data["tenure"])
    except (TypeError, ValueError) as exc:
        raise ValueError("tenure must be an integer.") from exc
    if tenure < 0 or tenure > 120:
        raise ValueError("tenure must be between 0 and 120 months.")
    cleaned["tenure"] = tenure

    try:
        monthly_charges = float(customer_data["MonthlyCharges"])
    except (TypeError, ValueError) as exc:
        raise ValueError("MonthlyCharges must be a valid number.") from exc
    if not np.isfinite(monthly_charges) or monthly_charges <= 0:
        raise ValueError("MonthlyCharges must be a positive finite number.")
    cleaned["MonthlyCharges"] = monthly_charges

    try:
        total_charges = float(customer_data["TotalCharges"])
    except (TypeError, ValueError) as exc:
        raise ValueError("TotalCharges must be a valid number.") from exc
    if not np.isfinite(total_charges) or total_charges < 0:
        raise ValueError("TotalCharges must be a non-negative finite number.")
    cleaned["TotalCharges"] = total_charges

    # Validate categorical fields
    for col, allowed in CATEGORICAL_ALLOWED_VALUES.items():
        val = customer_data[col]
        if not isinstance(val, str) or val not in allowed:
            raise ValueError(
                f"Invalid value for '{col}': {val!r}. Allowed values: {sorted(allowed)}"
            )
        cleaned[col] = val

    # Validate logical service dependencies
    if cleaned["PhoneService"] == "No" and cleaned["MultipleLines"] != "No phone service":
        raise ValueError("MultipleLines must be 'No phone service' when PhoneService is 'No'.")
    if cleaned["InternetService"] == "No":
        for addon in (
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ):
            if cleaned[addon] != "No internet service":
                raise ValueError(
                    f"{addon} must be 'No internet service' when InternetService is 'No'."
                )

    df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(np.int64)
    df["tenure"] = df["tenure"].astype(np.int64)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(np.float64)
    df["TotalCharges"] = df["TotalCharges"].astype(np.float64)
    return df


def classify_risk_level(churn_probability: float) -> str:
    """
    Classify churn probability into an actionable customer risk category.

    - Low Risk   : probability < 0.35
    - Medium Risk: 0.35 <= probability < 0.65
    - High Risk  : probability >= 0.65
    """
    if not isinstance(churn_probability, (int, float, np.floating)) or not np.isfinite(
        churn_probability
    ):
        raise ValueError("churn_probability must be a finite numeric value.")
    if churn_probability < 0.0 or churn_probability > 1.0:
        raise ValueError("churn_probability must be between 0.0 and 1.0.")

    if churn_probability < 0.35:
        return "Low Risk"
    if churn_probability < 0.65:
        return "Medium Risk"
    return "High Risk"


def get_retention_recommendation(risk_level: str, customer_data: dict[str, Any]) -> str:
    """Generate a tailored retention strategy recommendation based on risk and profile."""
    actions: list[str] = []

    if customer_data.get("Contract") == "Month-to-month":
        actions.append("offer a discounted 1-year or 2-year contract upgrade")
    if customer_data.get("InternetService") != "No" and (
        customer_data.get("OnlineSecurity") == "No"
        or customer_data.get("TechSupport") == "No"
    ):
        actions.append("provide a complimentary 3-month Online Security & Tech Support bundle")
    if customer_data.get("PaymentMethod") == "Electronic check":
        actions.append("incentivize switching to automatic bank/credit card billing")
    if int(customer_data.get("tenure", 0)) <= 12:
        actions.append("assign proactive early-tenure onboarding check-in")

    if risk_level == "High Risk":
        prefix = "Immediate retention outreach required: "
        fallback = "schedule a dedicated account-manager retention call with targeted loyalty credit."
    elif risk_level == "Medium Risk":
        prefix = "Proactive engagement recommended: "
        fallback = "send a personalized loyalty perk and service satisfaction check-in."
    else:
        return (
            "Customer shows strong retention stability. Maintain service quality and consider "
            "targeted loyalty rewards or add-on cross-sell opportunities."
        )

    if actions:
        return prefix + "; ".join(actions) + "."
    return prefix + fallback


def predict_churn(
    customer_data: dict[str, Any],
    model: Any | None = None,
    model_path: Path = DEFAULT_BEST_MODEL_PATH,
) -> dict[str, Any]:
    """
    Predict customer churn label, probability percentage, risk tier, and recommendation.
    """
    input_df = validate_customer_input(customer_data)
    pipeline = model if model is not None else load_best_model(model_path)

    pred_code = int(pipeline.predict(input_df)[0])
    churn_prob = float(pipeline.predict_proba(input_df)[0][1])
    churn_prob = float(np.clip(churn_prob, 0.0, 1.0))

    risk_level = classify_risk_level(churn_prob)
    prediction_label = "Likely to Churn" if pred_code == 1 else "Likely to Stay"
    recommendation = get_retention_recommendation(risk_level, customer_data)

    return {
        "prediction_code": pred_code,
        "prediction_label": prediction_label,
        "churn_probability": churn_prob,
        "churn_probability_pct": round(churn_prob * 100.0, 2),
        "risk_level": risk_level,
        "recommendation": recommendation,
        "feature_names": list(input_df.columns),
    }
