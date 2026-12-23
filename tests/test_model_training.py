"""
Validation test suite for Phase 4 model development, training, and evaluation.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.preprocess import (
    DEFAULT_DATA_PATH,
    DEFAULT_PREPROCESSOR_PATH,
    load_raw_data,
    prepare_features_and_target,
)
from src.train_model import (
    DEFAULT_CHARTS_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_RESULTS_DIR,
    METRIC_ORDER,
    train_and_evaluate_models,
)

EXPECTED_PHASE4_CHARTS = [
    "09_confusion_matrix_logistic_regression.png",
    "10_confusion_matrix_random_forest.png",
    "11_roc_curve_comparison.png",
    "12_precision_recall_comparison.png",
    "13_model_performance_comparison.png",
    "14_cv_score_comparison.png",
]


@pytest.fixture(scope="module")
def training_run():
    """Run model training & evaluation without overwriting saved disk artifacts."""
    return train_and_evaluate_models(save_artifacts=False)


@pytest.fixture(scope="module")
def raw_split():
    """Provide the exact deterministic 80/20 raw train-test split."""
    df = load_raw_data(DEFAULT_DATA_PATH)
    X, y, _, _ = prepare_features_and_target(df)
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def test_both_models_train_successfully(training_run) -> None:
    """Verify Logistic Regression and Random Forest both train with expected split sizes."""
    assert training_run.train_shape == (1600, 19)
    assert training_run.test_shape == (400, 19)
    assert set(training_run.model_results.keys()) == {
        "Logistic Regression",
        "Random Forest",
    }


def test_models_can_be_saved_and_loaded(raw_split) -> None:
    """Verify saved .pkl pipelines load via joblib and generate valid predictions."""
    _, X_test, _, _ = raw_split

    lr_path = DEFAULT_MODELS_DIR / "logistic_regression.pkl"
    rf_path = DEFAULT_MODELS_DIR / "random_forest.pkl"
    best_path = DEFAULT_MODELS_DIR / "best_model.pkl"

    for model_path in (lr_path, rf_path, best_path, DEFAULT_PREPROCESSOR_PATH):
        assert model_path.is_file(), f"Missing saved artifact: {model_path}"
        assert model_path.stat().st_size > 0

    lr_loaded = joblib.load(lr_path)
    rf_loaded = joblib.load(rf_path)
    best_loaded = joblib.load(best_path)

    for model in (lr_loaded, rf_loaded, best_loaded):
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)
        assert len(preds) == len(X_test)
        assert probs.shape == (len(X_test), 2)


def test_predictions_contain_valid_classes(training_run) -> None:
    """Verify predicted labels contain only valid binary classes {0, 1}."""
    for res in training_run.model_results.values():
        assert len(res.y_pred) == 400
        assert set(np.unique(res.y_pred)).issubset({0, 1})
        assert len(set(np.unique(res.y_pred))) == 2


def test_predicted_probabilities_valid(training_run, raw_split) -> None:
    """Verify predicted probabilities lie in [0, 1] and class probabilities sum to 1."""
    _, X_test, _, _ = raw_split
    for res in training_run.model_results.values():
        assert np.all((res.y_proba >= 0.0) & (res.y_proba <= 1.0))
        assert np.isfinite(res.y_proba).all()

        full_probs = res.pipeline.predict_proba(X_test)
        assert np.all((full_probs >= 0.0) & (full_probs <= 1.0))
        assert np.allclose(full_probs.sum(axis=1), 1.0)


def test_evaluation_metrics_and_roc_auc_valid(training_run) -> None:
    """Verify all 5 evaluation metrics and CV metrics are computed and ROC-AUC > 0.5."""
    assert list(training_run.comparison_df["Metric"]) == METRIC_ORDER

    for res in training_run.model_results.values():
        for metric in METRIC_ORDER:
            val = res.metrics[metric]
            assert 0.0 <= val <= 1.0
            cv_mean, cv_std = res.cv_summary[metric]
            assert 0.0 <= cv_mean <= 1.0
            assert cv_std >= 0.0

        assert 0.5 < res.metrics["ROC-AUC"] <= 1.0
        assert res.confusion.shape == (2, 2)
        assert int(res.confusion.sum()) == 400


def test_best_model_selection_works(training_run, raw_split) -> None:
    """Verify best model selection chooses a valid candidate matching best_model.pkl."""
    _, X_test, _, _ = raw_split
    assert training_run.best_model_name in {"Logistic Regression", "Random Forest"}
    assert len(training_run.selection_reason) > 20

    best_loaded = joblib.load(DEFAULT_MODELS_DIR / "best_model.pkl")
    in_memory_best = training_run.model_results[training_run.best_model_name].pipeline

    assert np.array_equal(best_loaded.predict(X_test), in_memory_best.predict(X_test))
    assert np.allclose(
        best_loaded.predict_proba(X_test), in_memory_best.predict_proba(X_test)
    )


def test_reports_and_charts_exist() -> None:
    """Verify all Phase 4 CSV, text reports, and 6 Royal Luxe charts exist on disk."""
    expected_reports = [
        DEFAULT_RESULTS_DIR / "model_comparison.csv",
        DEFAULT_RESULTS_DIR / "model_evaluation_report.txt",
        DEFAULT_RESULTS_DIR / "training_report.txt",
    ]
    for rpt in expected_reports:
        assert rpt.is_file(), f"Missing report: {rpt}"
        assert rpt.stat().st_size > 0

    comp_df = pd.read_csv(DEFAULT_RESULTS_DIR / "model_comparison.csv")
    assert list(comp_df.columns) == ["Metric", "Logistic Regression", "Random Forest"]
    assert list(comp_df["Metric"]) == METRIC_ORDER

    for chart_name in EXPECTED_PHASE4_CHARTS:
        chart_path = DEFAULT_CHARTS_DIR / chart_name
        assert chart_path.is_file(), f"Missing Phase 4 chart: {chart_path}"
        assert chart_path.stat().st_size > 0


def test_no_test_set_leakage(training_run, raw_split) -> None:
    """Verify each trained pipeline fitted its preprocessor strictly on X_train."""
    X_train, X_test, _, _ = raw_split
    df = load_raw_data(DEFAULT_DATA_PATH)
    X_full, _, num_cols, _ = prepare_features_and_target(df)

    expected_train_means = X_train[num_cols].mean().to_numpy()
    full_means = X_full[num_cols].mean().to_numpy()

    for res in training_run.model_results.values():
        preprocessor = res.pipeline.named_steps["preprocessor"]
        scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]

        assert np.allclose(scaler.mean_, expected_train_means)
        assert not np.allclose(scaler.mean_, full_means)

        # Scaled test numerical features must not be centered at exact 0
        test_transformed = preprocessor.transform(X_test)
        assert not np.allclose(test_transformed[:, : len(num_cols)].mean(axis=0), 0.0, atol=1e-5)
