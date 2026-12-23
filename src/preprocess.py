"""
Data Inspection and Preprocessing Pipeline for Customer Churn Prediction.

Implements Phase 3:
- Loads and validates `data/customer_churn.csv`.
- Separates model features (`X`) and binary target (`y`), excluding `customerID`.
- Builds a Scikit-learn `ColumnTransformer` combining:
  - Numerical pipeline: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` +
    `OneHotEncoder(handle_unknown="ignore")`
- Performs a stratified 80/20 train-test split (`random_state=42`) BEFORE fitting
  the preprocessor strictly on the training set to prevent data leakage.
- Serializes the fitted preprocessor to `models/preprocessor.pkl` using `joblib`
  and writes detailed reports to `results/preprocessing_report.txt` and
  `results/train_test_summary.txt`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"
DEFAULT_PREPROCESSOR_PATH = PROJECT_ROOT / "models" / "preprocessor.pkl"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "results" / "preprocessing_report.txt"
DEFAULT_SUMMARY_PATH = PROJECT_ROOT / "results" / "train_test_summary.txt"

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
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


@dataclass
class InspectionSummary:
    """Container for raw dataset inspection metadata."""

    shape: tuple[int, int]
    dtypes: dict[str, str]
    missing_counts: dict[str, int]
    duplicate_count: int


@dataclass
class PreprocessingResult:
    """Container for outputs of the Phase 3 preprocessing pipeline."""

    inspection: InspectionSummary
    numerical_features: list[str]
    categorical_features: list[str]
    selected_features: list[str]
    transformed_feature_names: list[str]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train_processed: np.ndarray
    X_test_processed: np.ndarray
    preprocessor: ColumnTransformer


def load_raw_data(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Load the customer churn CSV dataset and validate required schema.

    Parameters
    ----------
    data_path : Path
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Loaded raw DataFrame.
    """
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    return df


def inspect_dataset(df: pd.DataFrame) -> InspectionSummary:
    """Inspect dimensions, column data types, missing values, and duplicates."""
    return InspectionSummary(
        shape=df.shape,
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        missing_counts={col: int(cnt) for col, cnt in df.isna().sum().items()},
        duplicate_count=int(df.duplicated().sum()),
    )


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """
    Separate feature matrix X and binary target y, excluding customerID.

    Parameters
    ----------
    df : pd.DataFrame
        Validated raw customer churn DataFrame.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series, list[str], list[str]]
        (X, y, numerical_features, categorical_features)
    """
    unique_targets = set(df[TARGET_COLUMN].dropna().unique())
    if not unique_targets.issubset({"Yes", "No"}) or len(unique_targets) == 0:
        raise ValueError(f"Unexpected values in '{TARGET_COLUMN}': {unique_targets}")

    y = df[TARGET_COLUMN].map({"No": 0, "Yes": 1}).astype(int)
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN]).copy()

    numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    return X, y, numerical_features, categorical_features


def build_preprocessor(
    numerical_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """
    Construct the Scikit-learn ColumnTransformer preprocessing pipeline.

    Numerical features receive median imputation followed by StandardScaler.
    Categorical features receive most-frequent imputation followed by
    OneHotEncoder(handle_unknown="ignore").
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def _format_class_distribution(y_series: pd.Series) -> tuple[int, float, int, float]:
    """Return (no_count, no_pct, yes_count, yes_pct) for a binary churn series."""
    total = len(y_series)
    counts = y_series.value_counts()
    no_count = int(counts.get(0, 0))
    yes_count = int(counts.get(1, 0))
    no_pct = (no_count / total) * 100.0 if total else 0.0
    yes_pct = (yes_count / total) * 100.0 if total else 0.0
    return no_count, no_pct, yes_count, yes_pct


def _write_preprocessing_report(
    report_path: Path,
    result: PreprocessingResult,
    y_full: pd.Series,
) -> Path:
    """Write comprehensive preprocessing documentation to results/preprocessing_report.txt."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    full_no, full_no_pct, full_yes, full_yes_pct = _format_class_distribution(y_full)
    tr_no, tr_no_pct, tr_yes, tr_yes_pct = _format_class_distribution(result.y_train)
    te_no, te_no_pct, te_yes, te_yes_pct = _format_class_distribution(result.y_test)

    total_missing = sum(result.inspection.missing_counts.values())

    lines = [
        "=" * 78,
        "CUSTOMER CHURN PREDICTION - PREPROCESSING REPORT (PHASE 3)",
        "=" * 78,
        "",
        "1. ORIGINAL DATASET DIMENSIONS & INSPECTION",
        "-" * 78,
        f"Original Dimensions     : {result.inspection.shape[0]} rows x {result.inspection.shape[1]} columns",
        f"Total Missing Values    : {total_missing}",
        f"Duplicate Records       : {result.inspection.duplicate_count}",
        "",
        "2. FEATURE SELECTION & REMOVED COLUMNS",
        "-" * 78,
        f"Selected Model Features : {len(result.selected_features)} columns",
        f"Feature List            : {', '.join(result.selected_features)}",
        "",
        "Removed Columns & Reasons:",
        f"- {ID_COLUMN:<14s}: Unique customer identifier; excluded to prevent overfitting/memorization.",
        f"- {TARGET_COLUMN:<14s}: Target variable separated into binary y (No=0, Yes=1).",
        "",
        "3. FEATURE GROUPINGS",
        "-" * 78,
        f"Numerical Features ({len(result.numerical_features)}): {', '.join(result.numerical_features)}",
        f"Categorical Features ({len(result.categorical_features)}): {', '.join(result.categorical_features)}",
        "",
        "4. PREPROCESSING METHODS",
        "-" * 78,
        "Numerical Pipeline      : SimpleImputer(strategy='median') -> StandardScaler()",
        "Categorical Pipeline    : SimpleImputer(strategy='most_frequent') -> OneHotEncoder(handle_unknown='ignore')",
        "Pipeline Composition    : sklearn.compose.ColumnTransformer(remainder='drop')",
        "Serialization Format    : joblib -> models/preprocessor.pkl",
        "",
        "5. TRAIN-TEST SPLIT DIMENSIONS",
        "-" * 78,
        f"Raw Training Features   : {result.X_train.shape}",
        f"Raw Testing Features    : {result.X_test.shape}",
        f"Transformed Train Matrix: {result.X_train_processed.shape}",
        f"Transformed Test Matrix : {result.X_test_processed.shape}",
        f"Transformed Feature Count: {len(result.transformed_feature_names)}",
        "",
        "6. CLASS DISTRIBUTION BEFORE & AFTER SPLITTING (Churn)",
        "-" * 78,
        f"Full Dataset (n={len(y_full):4d})   : No (0) = {full_no:4d} ({full_no_pct:.2f}%) | Yes (1) = {full_yes:4d} ({full_yes_pct:.2f}%)",
        f"Training Set (n={len(result.y_train):4d})   : No (0) = {tr_no:4d} ({tr_no_pct:.2f}%) | Yes (1) = {tr_yes:4d} ({tr_yes_pct:.2f}%)",
        f"Testing Set  (n={len(result.y_test):4d})   : No (0) = {te_no:4d} ({te_no_pct:.2f}%) | Yes (1) = {te_yes:4d} ({te_yes_pct:.2f}%)",
        "",
        "7. DATA LEAKAGE PREVENTION",
        "-" * 78,
        "The dataset is split using stratified sampling (80% train / 20% test, random_state=42)",
        "BEFORE fitting any preprocessing transformer. All statistical parameters — imputation",
        "medians/modes (SimpleImputer), feature means and standard deviations (StandardScaler),",
        "and categorical vocabularies (OneHotEncoder) — are learned exclusively via",
        "`preprocessor.fit_transform(X_train)` on the 1,600 training rows. The held-out 400",
        "testing rows are transformed strictly via `preprocessor.transform(X_test)`, ensuring",
        "zero leakage of test-set statistics into training.",
        "",
        "8. TRANSFORMED FEATURE NAMES",
        "-" * 78,
    ]
    for idx, fname in enumerate(result.transformed_feature_names, start=1):
        lines.append(f"{idx:2d}. {fname}")
    lines.append("=" * 78)

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _write_train_test_summary(
    summary_path: Path,
    result: PreprocessingResult,
    y_full: pd.Series,
    test_size: float,
    random_state: int,
) -> Path:
    """Write stratified split and scaling verification summary to results/train_test_summary.txt."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    full_no, full_no_pct, full_yes, full_yes_pct = _format_class_distribution(y_full)
    tr_no, tr_no_pct, tr_yes, tr_yes_pct = _format_class_distribution(result.y_train)
    te_no, te_no_pct, te_yes, te_yes_pct = _format_class_distribution(result.y_test)

    n_num = len(result.numerical_features)
    train_num_means = np.mean(result.X_train_processed[:, :n_num], axis=0)
    train_num_stds = np.std(result.X_train_processed[:, :n_num], axis=0)
    test_num_means = np.mean(result.X_test_processed[:, :n_num], axis=0)
    test_num_stds = np.std(result.X_test_processed[:, :n_num], axis=0)

    lines = [
        "=" * 78,
        "TRAIN-TEST SPLIT & TRANSFORMATION SUMMARY",
        "=" * 78,
        f"Split Strategy     : Stratified (stratify=y)",
        f"Test Ratio         : {test_size:.2f} (Train: {1.0 - test_size:.2f})",
        f"Random State       : {random_state}",
        "",
        "DIMENSIONS",
        "-" * 78,
        f"Total Records      : {len(y_full)}",
        f"X_train (raw)      : {result.X_train.shape}",
        f"X_test  (raw)      : {result.X_test.shape}",
        f"X_train (processed): {result.X_train_processed.shape}",
        f"X_test  (processed): {result.X_test_processed.shape}",
        f"y_train            : {result.y_train.shape}",
        f"y_test             : {result.y_test.shape}",
        "",
        "STRATIFIED TARGET DISTRIBUTION",
        "-" * 78,
        f"Full Dataset : No={full_no} ({full_no_pct:.2f}%), Yes={full_yes} ({full_yes_pct:.2f}%)",
        f"Training Set : No={tr_no} ({tr_no_pct:.2f}%), Yes={tr_yes} ({tr_yes_pct:.2f}%)",
        f"Testing Set  : No={te_no} ({te_no_pct:.2f}%), Yes={te_yes} ({te_yes_pct:.2f}%)",
        "",
        "NUMERICAL SCALING VERIFICATION (TRAIN-ONLY FIT)",
        "-" * 78,
    ]
    for i, col in enumerate(result.numerical_features):
        lines.append(
            f"{col:<16s} | Train Mean: {train_num_means[i]:+.6f}, Std: {train_num_stds[i]:.6f}"
            f" | Test Mean: {test_num_means[i]:+.6f}, Std: {test_num_stds[i]:.6f}"
        )
    lines.append("=" * 78)

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def preprocess_and_split(
    data_path: Path = DEFAULT_DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    preprocessor_path: Path | None = DEFAULT_PREPROCESSOR_PATH,
    report_path: Path | None = DEFAULT_REPORT_PATH,
    summary_path: Path | None = DEFAULT_SUMMARY_PATH,
    save_artifacts: bool = True,
) -> PreprocessingResult:
    """
    Execute the complete Phase 3 preprocessing workflow without data leakage.

    Parameters
    ----------
    data_path : Path
        Path to the input CSV file.
    test_size : float, default=0.2
        Fraction of records allocated to the test set.
    random_state : int, default=42
        Random seed for stratified train-test splitting.
    preprocessor_path : Path | None
        Destination path for serialized preprocessor (`models/preprocessor.pkl`).
    report_path : Path | None
        Destination path for `results/preprocessing_report.txt`.
    summary_path : Path | None
        Destination path for `results/train_test_summary.txt`.
    save_artifacts : bool, default=True
        Whether to persist the preprocessor and text reports to disk.

    Returns
    -------
    PreprocessingResult
        Full preprocessing outputs, splits, and metadata.
    """
    df = load_raw_data(data_path)
    inspection = inspect_dataset(df)
    X, y, numerical_features, categorical_features = prepare_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    preprocessor = build_preprocessor(numerical_features, categorical_features)

    # Fit ONLY on training data to guarantee zero data leakage
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    transformed_names = preprocessor.get_feature_names_out().tolist()

    result = PreprocessingResult(
        inspection=inspection,
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        selected_features=X.columns.tolist(),
        transformed_feature_names=transformed_names,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_processed=X_train_processed,
        X_test_processed=X_test_processed,
        preprocessor=preprocessor,
    )

    if save_artifacts:
        if preprocessor_path is not None:
            preprocessor_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(preprocessor, preprocessor_path)
        if report_path is not None:
            _write_preprocessing_report(report_path, result, y)
        if summary_path is not None:
            _write_train_test_summary(summary_path, result, y, test_size, random_state)

    return result


if __name__ == "__main__":
    output = preprocess_and_split()
    print(f"Original shape         : {output.inspection.shape}")
    print(f"X_train / X_test (raw) : {output.X_train.shape} / {output.X_test.shape}")
    print(
        f"X_train / X_test (proc): {output.X_train_processed.shape} / {output.X_test_processed.shape}"
    )
    print(f"Transformed features   : {len(output.transformed_feature_names)}")
    print(f"Preprocessor saved to  : {DEFAULT_PREPROCESSOR_PATH}")
    print(f"Report saved to        : {DEFAULT_REPORT_PATH}")
    print(f"Summary saved to       : {DEFAULT_SUMMARY_PATH}")
