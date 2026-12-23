"""
Validation test suite for Phase 2 dataset generation and artifacts.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "dataset_report.txt"
CHARTS_DIR = PROJECT_ROOT / "results" / "charts"

REQUIRED_COLUMNS = [
    "customerID",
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
    "Churn",
]

EXPECTED_CHARTS = [
    "01_churn_distribution.png",
    "02_gender_distribution.png",
    "03_tenure_distribution.png",
    "04_monthly_charges_distribution.png",
    "05_contract_distribution.png",
    "06_churn_by_contract.png",
    "07_churn_by_internet_service.png",
    "08_correlation_heatmap.png",
]


@pytest.fixture(scope="module")
def churn_df() -> pd.DataFrame:
    """Load the generated customer churn CSV dataset."""
    assert DATASET_PATH.exists(), f"Dataset file missing: {DATASET_PATH}"
    return pd.read_csv(DATASET_PATH)


def test_dataset_file_exists() -> None:
    """Verify data/customer_churn.csv exists and is non-empty."""
    assert DATASET_PATH.is_file()
    assert DATASET_PATH.stat().st_size > 0


def test_exact_record_count(churn_df: pd.DataFrame) -> None:
    """Verify the dataset contains exactly 2,000 customer records."""
    assert len(churn_df) == 2000


def test_required_columns_exist(churn_df: pd.DataFrame) -> None:
    """Verify all 21 required columns exist in exact expected order."""
    assert list(churn_df.columns) == REQUIRED_COLUMNS


def test_customer_ids_are_unique(churn_df: pd.DataFrame) -> None:
    """Verify every customerID is non-null and unique."""
    assert churn_df["customerID"].notna().all()
    assert churn_df["customerID"].nunique() == 2000


def test_no_duplicate_records(churn_df: pd.DataFrame) -> None:
    """Verify there are zero duplicate rows."""
    assert int(churn_df.duplicated().sum()) == 0


def test_no_unintended_missing_values(churn_df: pd.DataFrame) -> None:
    """Verify there are zero missing values across all columns."""
    assert int(churn_df.isna().sum().sum()) == 0


def test_churn_values_only_yes_and_no(churn_df: pd.DataFrame) -> None:
    """Verify Churn contains strictly 'Yes' and 'No' values, both represented."""
    unique_churn = set(churn_df["Churn"].unique())
    assert unique_churn == {"Yes", "No"}


def test_numerical_columns_valid(churn_df: pd.DataFrame) -> None:
    """Verify numerical columns have valid types, ranges, and finite values."""
    assert set(churn_df["SeniorCitizen"].unique()).issubset({0, 1})

    assert pd.api.types.is_numeric_dtype(churn_df["tenure"])
    assert (churn_df["tenure"] >= 1).all()
    assert (churn_df["tenure"] <= 72).all()

    assert pd.api.types.is_numeric_dtype(churn_df["MonthlyCharges"])
    assert np.isfinite(churn_df["MonthlyCharges"]).all()
    assert (churn_df["MonthlyCharges"] > 0).all()


def test_total_charges_valid_and_consistent(churn_df: pd.DataFrame) -> None:
    """Verify TotalCharges values are finite, positive, and logically tied to tenure * MonthlyCharges."""
    assert pd.api.types.is_numeric_dtype(churn_df["TotalCharges"])
    assert np.isfinite(churn_df["TotalCharges"]).all()
    assert (churn_df["TotalCharges"] > 0).all()

    expected_baseline = churn_df["tenure"] * churn_df["MonthlyCharges"]
    correlation = churn_df["TotalCharges"].corr(expected_baseline)
    assert correlation > 0.98

    ratio = churn_df["TotalCharges"] / expected_baseline
    assert (ratio >= 0.70).all()
    assert (ratio <= 1.35).all()


def test_service_dependencies_consistent(churn_df: pd.DataFrame) -> None:
    """Verify dependent service flags align with PhoneService and InternetService."""
    no_phone = churn_df["PhoneService"] == "No"
    assert (churn_df.loc[no_phone, "MultipleLines"] == "No phone service").all()

    no_internet = churn_df["InternetService"] == "No"
    internet_addons = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for col in internet_addons:
        assert (churn_df.loc[no_internet, col] == "No internet service").all()


def test_report_and_charts_generated() -> None:
    """Verify the dataset report and all 8 Royal Luxe charts exist."""
    assert REPORT_PATH.is_file()
    assert REPORT_PATH.stat().st_size > 0
    for chart_name in EXPECTED_CHARTS:
        chart_path = CHARTS_DIR / chart_name
        assert chart_path.is_file(), f"Missing chart: {chart_path}"
        assert chart_path.stat().st_size > 0
