"""
Validation test suite for Phase 5 prediction service and input validation.
"""

import numpy as np
import pytest

from src.predict import (
    DEFAULT_BEST_MODEL_PATH,
    DEFAULT_MODELS_DIR,
    FEATURE_COLUMNS,
    classify_risk_level,
    load_artifacts,
    load_best_model,
    predict_churn,
    validate_customer_input,
)
from src.preprocess import DEFAULT_DATA_PATH, load_raw_data, prepare_features_and_target


@pytest.fixture
def high_risk_customer() -> dict:
    """Return a realistic high-risk customer profile."""
    return {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 96.50,
        "TotalCharges": 193.00,
    }


@pytest.fixture
def low_risk_customer() -> dict:
    """Return a realistic low-risk loyal customer profile."""
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 64,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 68.00,
        "TotalCharges": 4350.00,
    }


def test_model_loading() -> None:
    """Verify models/best_model.pkl loads cleanly via load_best_model and load_artifacts."""
    model_a = load_best_model(DEFAULT_BEST_MODEL_PATH)
    model_b = load_artifacts(DEFAULT_MODELS_DIR)
    assert hasattr(model_a, "predict")
    assert hasattr(model_a, "predict_proba")
    assert type(model_a.named_steps["classifier"]).__name__ == "LogisticRegression"
    assert type(model_b.named_steps["classifier"]).__name__ == "LogisticRegression"


def test_correct_input_feature_names(high_risk_customer: dict) -> None:
    """Verify validated DataFrame columns exactly match the 19 training features."""
    raw_df = load_raw_data(DEFAULT_DATA_PATH)
    X_train_schema, _, _, _ = prepare_features_and_target(raw_df)

    validated_df = validate_customer_input(high_risk_customer)
    assert list(validated_df.columns) == FEATURE_COLUMNS
    assert list(validated_df.columns) == list(X_train_schema.columns)
    assert validated_df.shape == (1, 19)


def test_valid_customer_prediction_and_probability_range(
    high_risk_customer: dict, low_risk_customer: dict
) -> None:
    """Verify valid customer predictions output valid labels, recommendations, and [0, 1] probabilities."""
    high_res = predict_churn(high_risk_customer)
    low_res = predict_churn(low_risk_customer)

    for res in (high_res, low_res):
        assert res["prediction_code"] in (0, 1)
        assert res["prediction_label"] in {"Likely to Churn", "Likely to Stay"}
        assert 0.0 <= res["churn_probability"] <= 1.0
        assert 0.0 <= res["churn_probability_pct"] <= 100.0
        assert np.isfinite(res["churn_probability"])
        assert res["risk_level"] in {"Low Risk", "Medium Risk", "High Risk"}
        assert isinstance(res["recommendation"], str) and len(res["recommendation"]) > 10
        assert res["feature_names"] == FEATURE_COLUMNS

    assert high_res["churn_probability"] > low_res["churn_probability"]
    assert high_res["prediction_label"] == "Likely to Churn"
    assert low_res["prediction_label"] == "Likely to Stay"


def test_risk_classification_tiers() -> None:
    """Verify probability-to-risk-tier boundaries and invalid probability handling."""
    assert classify_risk_level(0.0) == "Low Risk"
    assert classify_risk_level(0.349) == "Low Risk"
    assert classify_risk_level(0.35) == "Medium Risk"
    assert classify_risk_level(0.649) == "Medium Risk"
    assert classify_risk_level(0.65) == "High Risk"
    assert classify_risk_level(1.0) == "High Risk"

    with pytest.raises(ValueError):
        classify_risk_level(-0.01)
    with pytest.raises(ValueError):
        classify_risk_level(1.05)


def test_invalid_input_handling(high_risk_customer: dict) -> None:
    """Verify invalid or inconsistent customer payloads raise informative ValueErrors."""
    with pytest.raises(ValueError, match="non-empty dictionary"):
        predict_churn({})

    missing_field = dict(high_risk_customer)
    missing_field.pop("Contract")
    with pytest.raises(ValueError, match="Missing required customer features"):
        predict_churn(missing_field)

    bad_contract = dict(high_risk_customer)
    bad_contract["Contract"] = "Five year"
    with pytest.raises(ValueError, match="Invalid value for 'Contract'"):
        predict_churn(bad_contract)

    bad_tenure = dict(high_risk_customer)
    bad_tenure["tenure"] = -5
    with pytest.raises(ValueError, match="tenure"):
        predict_churn(bad_tenure)

    bad_senior = dict(high_risk_customer)
    bad_senior["SeniorCitizen"] = 2
    with pytest.raises(ValueError, match="SeniorCitizen"):
        predict_churn(bad_senior)

    bad_charges = dict(high_risk_customer)
    bad_charges["MonthlyCharges"] = 0.0
    with pytest.raises(ValueError, match="MonthlyCharges"):
        predict_churn(bad_charges)

    inconsistent_phone = dict(high_risk_customer)
    inconsistent_phone["PhoneService"] = "No"
    inconsistent_phone["MultipleLines"] = "Yes"
    with pytest.raises(ValueError, match="No phone service"):
        predict_churn(inconsistent_phone)

    inconsistent_internet = dict(high_risk_customer)
    inconsistent_internet["InternetService"] = "No"
    inconsistent_internet["OnlineSecurity"] = "Yes"
    with pytest.raises(ValueError, match="No internet service"):
        predict_churn(inconsistent_internet)
