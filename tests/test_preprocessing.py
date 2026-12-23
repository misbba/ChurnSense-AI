"""
Validation test suite for Phase 3 data preprocessing pipeline and artifacts.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    DEFAULT_DATA_PATH,
    DEFAULT_PREPROCESSOR_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_SUMMARY_PATH,
    load_raw_data,
    prepare_features_and_target,
    preprocess_and_split,
)


@pytest.fixture(scope="module")
def prep_result():
    """Run preprocessing without overwriting disk artifacts for isolated unit assertions."""
    return preprocess_and_split(save_artifacts=False)


def test_dataset_loading(tmp_path: Path) -> None:
    """Verify dataset loads with expected (2000, 21) shape and validates missing columns."""
    df = load_raw_data(DEFAULT_DATA_PATH)
    assert df.shape == (2000, 21)

    bad_df = df.drop(columns=["MonthlyCharges"])
    bad_csv = tmp_path / "bad_schema.csv"
    bad_df.to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw_data(bad_csv)


def test_target_separation_and_customer_id_exclusion(prep_result) -> None:
    """Verify Churn is separated as binary y and customerID is excluded from features."""
    df = load_raw_data(DEFAULT_DATA_PATH)
    X, y, num_cols, cat_cols = prepare_features_and_target(df)

    assert "Churn" not in X.columns
    assert "customerID" not in X.columns
    assert X.shape == (2000, 19)
    assert set(y.unique()) == {0, 1}
    assert len(num_cols) + len(cat_cols) == 19

    for name in prep_result.transformed_feature_names:
        assert "customerID" not in name
        assert "Churn" not in name


def test_train_test_dimensions(prep_result) -> None:
    """Verify 80/20 split yields 1,600 train and 400 test records with consistent transformed shape."""
    assert prep_result.X_train.shape == (1600, 19)
    assert prep_result.X_test.shape == (400, 19)
    assert prep_result.y_train.shape == (1600,)
    assert prep_result.y_test.shape == (400,)

    n_transformed = len(prep_result.transformed_feature_names)
    assert n_transformed > 19
    assert prep_result.X_train_processed.shape == (1600, n_transformed)
    assert prep_result.X_test_processed.shape == (400, n_transformed)


def test_stratified_splitting(prep_result) -> None:
    """Verify churn proportion is preserved across full, train, and test sets."""
    df = load_raw_data(DEFAULT_DATA_PATH)
    full_rate = (df["Churn"] == "Yes").mean()
    train_rate = prep_result.y_train.mean()
    test_rate = prep_result.y_test.mean()

    assert abs(train_rate - full_rate) < 0.005
    assert abs(test_rate - full_rate) < 0.005


def test_missing_value_handling(prep_result) -> None:
    """Verify median and most-frequent imputers cleanly handle missing values."""
    sample_with_nans = prep_result.X_test.iloc[:10].copy()
    sample_with_nans.iloc[0, sample_with_nans.columns.get_loc("tenure")] = np.nan
    sample_with_nans.iloc[1, sample_with_nans.columns.get_loc("MonthlyCharges")] = np.nan
    sample_with_nans.iloc[2, sample_with_nans.columns.get_loc("Contract")] = np.nan
    sample_with_nans.iloc[3, sample_with_nans.columns.get_loc("PaymentMethod")] = np.nan

    transformed = prep_result.preprocessor.transform(sample_with_nans)
    assert not np.isnan(transformed).any()
    assert np.isfinite(transformed).all()


def test_categorical_encoding_and_unknown_handling(prep_result) -> None:
    """Verify OneHotEncoder creates binary columns and ignores unseen categories."""
    n_num = len(prep_result.numerical_features)
    cat_block = prep_result.X_train_processed[:, n_num:]
    assert set(np.unique(cat_block)).issubset({0.0, 1.0})

    unseen_sample = prep_result.X_test.iloc[:2].copy()
    unseen_sample.iloc[0, unseen_sample.columns.get_loc("Contract")] = "Five year"
    unseen_sample.iloc[1, unseen_sample.columns.get_loc("InternetService")] = "Satellite"

    transformed = prep_result.preprocessor.transform(unseen_sample)
    assert transformed.shape == (2, len(prep_result.transformed_feature_names))
    assert np.isfinite(transformed).all()


def test_numerical_scaling(prep_result) -> None:
    """Verify StandardScaler standardizes training numerical features to mean ~0 and std ~1."""
    n_num = len(prep_result.numerical_features)
    train_num = prep_result.X_train_processed[:, :n_num]

    means = np.mean(train_num, axis=0)
    stds = np.std(train_num, axis=0)

    assert np.allclose(means, 0.0, atol=1e-7)
    assert np.allclose(stds, 1.0, atol=1e-7)


def test_preprocessor_serialization_and_loading(prep_result) -> None:
    """Verify saved preprocessor.pkl loads via joblib and reproduces exact transforms."""
    assert DEFAULT_PREPROCESSOR_PATH.is_file()
    loaded_preprocessor = joblib.load(DEFAULT_PREPROCESSOR_PATH)

    retransformed_test = loaded_preprocessor.transform(prep_result.X_test)
    assert np.allclose(retransformed_test, prep_result.X_test_processed)


def test_no_data_leakage(prep_result) -> None:
    """Verify scaler and imputer statistics were fit strictly on X_train, not full X."""
    df = load_raw_data(DEFAULT_DATA_PATH)
    X_full, _, num_cols, _ = prepare_features_and_target(df)

    num_pipeline = prep_result.preprocessor.named_transformers_["num"]
    fitted_scaler = num_pipeline.named_steps["scaler"]
    fitted_imputer = num_pipeline.named_steps["imputer"]

    expected_train_medians = prep_result.X_train[num_cols].median().to_numpy()
    expected_train_means = prep_result.X_train[num_cols].mean().to_numpy()
    full_means = X_full[num_cols].mean().to_numpy()

    assert np.allclose(fitted_imputer.statistics_, expected_train_medians)
    assert np.allclose(fitted_scaler.mean_, expected_train_means)
    assert not np.allclose(fitted_scaler.mean_, full_means)

    # Test set scaled means should not be identically 0.0 (proves no fit on test data)
    n_num = len(num_cols)
    test_num_means = np.mean(prep_result.X_test_processed[:, :n_num], axis=0)
    assert not np.allclose(test_num_means, 0.0, atol=1e-5)


def test_reports_saved() -> None:
    """Verify preprocessing report and train-test summary files exist and are non-empty."""
    assert DEFAULT_REPORT_PATH.is_file()
    assert DEFAULT_REPORT_PATH.stat().st_size > 0
    assert DEFAULT_SUMMARY_PATH.is_file()
    assert DEFAULT_SUMMARY_PATH.stat().st_size > 0
