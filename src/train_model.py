"""
Machine Learning Model Development, Cross-Validation, and Evaluation Module.

Implements Phase 4:
- Reuses Phase 2 dataset (`data/customer_churn.csv`) and Phase 3 preprocessing
  (`src/preprocess.py`) with a stratified 80:20 train-test split (`random_state=42`).
- Trains and evaluates two classification models inside leak-free Scikit-learn
  Pipelines (`preprocessor` + `classifier`):
  1. Logistic Regression (`class_weight="balanced"`, `random_state=42`)
  2. Random Forest Classifier (`class_weight="balanced"`, `random_state=42`)
- Runs 5-fold Stratified Cross-Validation on the training set only (fitting
  preprocessing independently inside each fold).
- Evaluates final generalization on the untouched holdout test set using
  Accuracy, Precision, Recall, F1-score, and ROC-AUC.
- Selects the preferred model with emphasis on Recall, F1-score, and ROC-AUC.
- Exports serialized models (`models/*.pkl`), evaluation reports (`results/`),
  and Royal Luxe Analytics charts (`results/charts/`).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    DEFAULT_DATA_PATH,
    build_preprocessor,
    load_raw_data,
    prepare_features_and_target,
)

# Royal Luxe Analytics Palette (strictly enforced)
PALETTE = {
    "deep_burgundy": "#351525",
    "wine": "#57263D",
    "dusty_rose": "#A65D78",
    "champagne_gold": "#C6A15B",
    "warm_ivory": "#F5EFE7",
    "soft_beige": "#E6D8CE",
}

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CHARTS_DIR = DEFAULT_RESULTS_DIR / "charts"

METRIC_ORDER = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]


@dataclass
class ModelEvaluationResult:
    """Stores trained pipeline, cross-validation summary, and holdout test metrics."""

    name: str
    pipeline: Pipeline
    cv_summary: dict[str, tuple[float, float]]
    metrics: dict[str, float]
    confusion: np.ndarray
    classification_rep: str
    y_pred: np.ndarray
    y_proba: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    pr_precision: np.ndarray
    pr_recall: np.ndarray
    average_precision: float


@dataclass
class TrainingRunResult:
    """Container for full Phase 4 training, evaluation, and selection outputs."""

    train_shape: tuple[int, int]
    test_shape: tuple[int, int]
    model_results: dict[str, ModelEvaluationResult]
    comparison_df: pd.DataFrame
    best_model_name: str
    selection_scores: dict[str, float]
    selection_reason: str
    saved_models: dict[str, Path]
    saved_reports: dict[str, Path]
    saved_charts: list[Path]


def _build_candidate_pipelines(
    numerical_features: list[str],
    categorical_features: list[str],
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Create unfitted leak-free Pipelines for Logistic Regression and Random Forest."""
    lr_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical_features, categorical_features)),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numerical_features, categorical_features)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=10,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression": lr_pipeline,
        "Random Forest": rf_pipeline,
    }


def _evaluate_single_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> ModelEvaluationResult:
    """Run leak-free CV on training folds, fit on full X_train, and evaluate on X_test."""
    scoring = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1-score": "f1",
        "ROC-AUC": "roc_auc",
    }

    # Each CV fold clones and fits the full Pipeline (including preprocessor) only on fold train data
    cv_raw = cross_validate(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
    )
    cv_summary = {
        metric: (
            float(np.mean(cv_raw[f"test_{metric}"])),
            float(np.std(cv_raw[f"test_{metric}"])),
        )
        for metric in METRIC_ORDER
    }

    # Fit final pipeline on full training split only
    fitted_pipeline = clone(pipeline)
    fitted_pipeline.fit(X_train, y_train)

    y_pred = fitted_pipeline.predict(X_test)
    y_proba = fitted_pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": float(accuracy_score(y_test, y_pred)),
        "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_test, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, y_proba)),
    }

    cm = confusion_matrix(y_test, y_pred)
    clf_rep = classification_report(
        y_test,
        y_pred,
        target_names=["No Churn (0)", "Churn (1)"],
        digits=4,
    )

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    pr_precision, pr_recall, _ = precision_recall_curve(y_test, y_proba)
    avg_precision = float(average_precision_score(y_test, y_proba))

    return ModelEvaluationResult(
        name=name,
        pipeline=fitted_pipeline,
        cv_summary=cv_summary,
        metrics=metrics,
        confusion=cm,
        classification_rep=clf_rep,
        y_pred=y_pred,
        y_proba=y_proba,
        fpr=fpr,
        tpr=tpr,
        pr_precision=pr_precision,
        pr_recall=pr_recall,
        average_precision=avg_precision,
    )


def _select_best_model(
    results: dict[str, ModelEvaluationResult],
) -> tuple[str, dict[str, float], str]:
    """
    Select the preferred churn model prioritizing Recall, F1-score, and ROC-AUC.

    Weights: Recall (0.35), F1-score (0.35), ROC-AUC (0.25), Accuracy (0.05).
    """
    scores: dict[str, float] = {}
    for name, res in results.items():
        m = res.metrics
        scores[name] = (
            0.35 * m["Recall"]
            + 0.35 * m["F1-score"]
            + 0.25 * m["ROC-AUC"]
            + 0.05 * m["Accuracy"]
        )

    best_name = max(
        scores,
        key=lambda n: (
            round(scores[n], 6),
            results[n].metrics["ROC-AUC"],
            results[n].metrics["Recall"],
        ),
    )
    other_name = [n for n in results if n != best_name][0]
    best_m = results[best_name].metrics
    other_m = results[other_name].metrics

    best_tp = int(results[best_name].confusion[1, 1])
    best_fn = int(results[best_name].confusion[1, 0])
    other_tp = int(results[other_name].confusion[1, 1])
    other_fn = int(results[other_name].confusion[1, 0])

    reason = (
        f"{best_name} is selected as the best model (weighted churn-priority score: "
        f"{scores[best_name]:.4f} vs {scores[other_name]:.4f} for {other_name}). "
        f"On the untouched holdout set, {best_name} achieved Recall={best_m['Recall']:.4f} "
        f"({best_tp} churners detected, {best_fn} missed vs {other_tp} detected / {other_fn} missed "
        f"for {other_name}), F1-score={best_m['F1-score']:.4f} (vs {other_m['F1-score']:.4f}), "
        f"and ROC-AUC={best_m['ROC-AUC']:.4f} (vs {other_m['ROC-AUC']:.4f}). "
        f"Because missing an at-risk customer (false negative) is costlier than a proactive retention "
        f"outreach, stronger Recall, F1-score, and probability ranking (ROC-AUC) make {best_name} "
        f"the preferred production candidate."
    )

    return best_name, scores, reason


def _apply_royal_luxe_style() -> None:
    """Apply consistent Royal Luxe Analytics styling across Matplotlib figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["warm_ivory"],
            "axes.facecolor": PALETTE["warm_ivory"],
            "axes.edgecolor": PALETTE["wine"],
            "axes.labelcolor": PALETTE["deep_burgundy"],
            "axes.titlecolor": PALETTE["deep_burgundy"],
            "xtick.color": PALETTE["deep_burgundy"],
            "ytick.color": PALETTE["deep_burgundy"],
            "text.color": PALETTE["deep_burgundy"],
            "grid.color": PALETTE["soft_beige"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.9,
            "font.family": "sans-serif",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def _style_axes(ax: plt.Axes) -> None:
    """Apply clean axis borders and subtle Warm Ivory / Soft Beige gridlines."""
    ax.set_facecolor(PALETTE["warm_ivory"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["wine"])
    ax.spines["bottom"].set_color(PALETTE["wine"])
    ax.grid(True, color=PALETTE["soft_beige"], linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)


def _plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    output_path: Path,
) -> Path:
    """Render and save a Royal Luxe confusion matrix heatmap."""
    royal_cm_cmap = LinearSegmentedColormap.from_list(
        "royal_luxe_cm",
        [
            PALETTE["warm_ivory"],
            PALETTE["soft_beige"],
            PALETTE["dusty_rose"],
            PALETTE["wine"],
            PALETTE["deep_burgundy"],
        ],
    )

    total = cm.sum()
    annot_labels = np.empty_like(cm, dtype=object)
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            annot_labels[r, c] = f"{cm[r, c]:,}\n({cm[r, c] / total * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap=royal_cm_cmap,
        cbar=True,
        square=True,
        linewidths=1.8,
        linecolor=PALETTE["warm_ivory"],
        xticklabels=["Predicted: No", "Predicted: Yes"],
        yticklabels=["Actual: No", "Actual: Yes"],
        annot_kws={"fontsize": 11, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(title, pad=14)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    return output_path


def _generate_phase4_charts(
    results: dict[str, ModelEvaluationResult],
    y_test: pd.Series,
    charts_dir: Path,
) -> list[Path]:
    """Generate and save all 6 Phase 4 evaluation charts in Royal Luxe Analytics palette."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    _apply_royal_luxe_style()

    saved_paths: list[Path] = []
    lr_res = results["Logistic Regression"]
    rf_res = results["Random Forest"]

    # 1. Logistic Regression confusion matrix
    saved_paths.append(
        _plot_confusion_matrix(
            lr_res.confusion,
            "Confusion Matrix — Logistic Regression (Holdout Test)",
            charts_dir / "09_confusion_matrix_logistic_regression.png",
        )
    )

    # 2. Random Forest confusion matrix
    saved_paths.append(
        _plot_confusion_matrix(
            rf_res.confusion,
            "Confusion Matrix — Random Forest Classifier (Holdout Test)",
            charts_dir / "10_confusion_matrix_random_forest.png",
        )
    )

    # 3. ROC curve comparison
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.plot(
        lr_res.fpr,
        lr_res.tpr,
        color=PALETTE["deep_burgundy"],
        linewidth=2.5,
        label=f"Logistic Regression (ROC-AUC = {lr_res.metrics['ROC-AUC']:.4f})",
    )
    ax.plot(
        rf_res.fpr,
        rf_res.tpr,
        color=PALETTE["champagne_gold"],
        linewidth=2.5,
        label=f"Random Forest (ROC-AUC = {rf_res.metrics['ROC-AUC']:.4f})",
    )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
        color=PALETTE["dusty_rose"],
        label="Random Baseline (AUC = 0.5000)",
    )
    _style_axes(ax)
    ax.set_title("ROC Curve Comparison (Holdout Test Set)", pad=14)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.03)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["wine"],
    )
    roc_path = charts_dir / "11_roc_curve_comparison.png"
    fig.savefig(roc_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(roc_path)

    # 4. Precision-Recall curve comparison
    baseline_prevalence = float(y_test.mean())
    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.plot(
        lr_res.pr_recall,
        lr_res.pr_precision,
        color=PALETTE["deep_burgundy"],
        linewidth=2.5,
        label=f"Logistic Regression (AP = {lr_res.average_precision:.4f})",
    )
    ax.plot(
        rf_res.pr_recall,
        rf_res.pr_precision,
        color=PALETTE["champagne_gold"],
        linewidth=2.5,
        label=f"Random Forest (AP = {rf_res.average_precision:.4f})",
    )
    ax.axhline(
        baseline_prevalence,
        linestyle="--",
        linewidth=1.5,
        color=PALETTE["dusty_rose"],
        label=f"Positive Class Baseline ({baseline_prevalence:.2f})",
    )
    _style_axes(ax)
    ax.set_title("Precision-Recall Curve Comparison (Holdout Test Set)", pad=14)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["wine"],
    )
    pr_path = charts_dir / "12_precision_recall_comparison.png"
    fig.savefig(pr_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(pr_path)

    # 5. Model performance comparison (Holdout test set)
    x_pos = np.arange(len(METRIC_ORDER))
    bar_width = 0.36
    lr_vals = [lr_res.metrics[m] for m in METRIC_ORDER]
    rf_vals = [rf_res.metrics[m] for m in METRIC_ORDER]

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    bars_lr = ax.bar(
        x_pos - bar_width / 2,
        lr_vals,
        width=bar_width,
        color=PALETTE["wine"],
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
        label="Logistic Regression",
        zorder=3,
    )
    bars_rf = ax.bar(
        x_pos + bar_width / 2,
        rf_vals,
        width=bar_width,
        color=PALETTE["champagne_gold"],
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
        label="Random Forest",
        zorder=3,
    )
    for bars in (bars_lr, bars_rf):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=PALETTE["deep_burgundy"],
                xytext=(0, 4),
                textcoords="offset points",
            )
    _style_axes(ax)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(METRIC_ORDER)
    ax.set_ylim(0.0, 1.10)
    ax.set_title("Model Performance Comparison (Holdout Test Set)", pad=14)
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Score")
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["wine"],
    )
    perf_path = charts_dir / "13_model_performance_comparison.png"
    fig.savefig(perf_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(perf_path)

    # 6. Cross-validation score comparison (5-fold mean +/- std)
    lr_cv_means = [lr_res.cv_summary[m][0] for m in METRIC_ORDER]
    lr_cv_stds = [lr_res.cv_summary[m][1] for m in METRIC_ORDER]
    rf_cv_means = [rf_res.cv_summary[m][0] for m in METRIC_ORDER]
    rf_cv_stds = [rf_res.cv_summary[m][1] for m in METRIC_ORDER]

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    bars_lr_cv = ax.bar(
        x_pos - bar_width / 2,
        lr_cv_means,
        yerr=lr_cv_stds,
        capsize=4,
        error_kw={"elinewidth": 1.3, "ecolor": PALETTE["deep_burgundy"]},
        width=bar_width,
        color=PALETTE["deep_burgundy"],
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
        label="Logistic Regression (5-Fold CV)",
        zorder=3,
    )
    bars_rf_cv = ax.bar(
        x_pos + bar_width / 2,
        rf_cv_means,
        yerr=rf_cv_stds,
        capsize=4,
        error_kw={"elinewidth": 1.3, "ecolor": PALETTE["deep_burgundy"]},
        width=bar_width,
        color=PALETTE["dusty_rose"],
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
        label="Random Forest (5-Fold CV)",
        zorder=3,
    )
    for bars, stds in ((bars_lr_cv, lr_cv_stds), (bars_rf_cv, rf_cv_stds)):
        for bar, std in zip(bars, stds):
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, h + std),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=PALETTE["deep_burgundy"],
                xytext=(0, 4),
                textcoords="offset points",
            )
    _style_axes(ax)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(METRIC_ORDER)
    ax.set_ylim(0.0, 1.12)
    ax.set_title("5-Fold Stratified Cross-Validation Score Comparison", pad=14)
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Mean CV Score (±1 SD)")
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["wine"],
    )
    cv_path = charts_dir / "14_cv_score_comparison.png"
    fig.savefig(cv_path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(cv_path)

    return saved_paths


def _write_reports(
    results_dir: Path,
    train_shape: tuple[int, int],
    test_shape: tuple[int, int],
    results: dict[str, ModelEvaluationResult],
    comparison_df: pd.DataFrame,
    best_name: str,
    selection_scores: dict[str, float],
    selection_reason: str,
    random_state: int,
) -> dict[str, Path]:
    """Write model_comparison.csv, model_evaluation_report.txt, and training_report.txt."""
    results_dir.mkdir(parents=True, exist_ok=True)

    comparison_csv_path = results_dir / "model_comparison.csv"
    eval_report_path = results_dir / "model_evaluation_report.txt"
    training_report_path = results_dir / "training_report.txt"

    comparison_export = comparison_df.copy()
    for col in ("Logistic Regression", "Random Forest"):
        comparison_export[col] = comparison_export[col].round(4)
    comparison_export.to_csv(comparison_csv_path, index=False)

    lr_res = results["Logistic Regression"]
    rf_res = results["Random Forest"]

    eval_lines = [
        "=" * 80,
        "CUSTOMER CHURN PREDICTION - MODEL EVALUATION REPORT (PHASE 4)",
        "=" * 80,
        "",
        "1. DATASET SPLIT & EVALUATION PROTOCOL",
        "-" * 80,
        f"Training Set Size      : {train_shape[0]} rows x {train_shape[1]} raw features (80%)",
        f"Holdout Test Set Size  : {test_shape[0]} rows x {test_shape[1]} raw features (20%)",
        f"Split Strategy         : Stratified (stratify=y, random_state={random_state})",
        "Cross-Validation       : 5-Fold StratifiedKFold on training set only (shuffle=True, random_state=42)",
        "Leakage Control        : Full Pipeline (ColumnTransformer + Classifier) fit per CV fold & on X_train only.",
        "",
        "2. MODEL CONFIGURATIONS",
        "-" * 80,
        f"Logistic Regression    : {lr_res.pipeline.named_steps['classifier']}",
        f"Random Forest          : {rf_res.pipeline.named_steps['classifier']}",
        "",
        "3. 5-FOLD CROSS-VALIDATION RESULTS (TRAINING SET)",
        "-" * 80,
    ]
    for model_name in ("Logistic Regression", "Random Forest"):
        eval_lines.append(f"[{model_name}]")
        for metric in METRIC_ORDER:
            mean_v, std_v = results[model_name].cv_summary[metric]
            eval_lines.append(f"  {metric:<12s}: {mean_v:.4f} (+/- {std_v:.4f})")

    eval_lines.extend(
        [
            "",
            "4. HOLDOUT TEST SET COMPARISON TABLE",
            "-" * 80,
            comparison_export.to_string(index=False),
            "",
            "5. CONFUSION MATRICES (HOLDOUT TEST SET: [[TN, FP], [FN, TP]])",
            "-" * 80,
        ]
    )
    for model_name in ("Logistic Regression", "Random Forest"):
        cm = results[model_name].confusion
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        eval_lines.append(
            f"{model_name:<20s}: TN={tn:3d}, FP={fp:3d}, FN={fn:3d}, TP={tp:3d} | Matrix={cm.tolist()}"
        )

    eval_lines.extend(
        [
            "",
            "6. CLASSIFICATION REPORTS (HOLDOUT TEST SET)",
            "-" * 80,
            "--- Logistic Regression ---",
            lr_res.classification_rep.strip(),
            "",
            "--- Random Forest ---",
            rf_res.classification_rep.strip(),
            "",
            "7. BEST MODEL SELECTION & REASONING",
            "-" * 80,
            f"Selected Model         : {best_name}",
            f"Composite Scores       : Logistic Regression = {selection_scores['Logistic Regression']:.4f} | Random Forest = {selection_scores['Random Forest']:.4f}",
            selection_reason,
            "=" * 80,
        ]
    )
    eval_report_path.write_text("\n".join(eval_lines) + "\n", encoding="utf-8")

    training_lines = [
        "=" * 80,
        "CUSTOMER CHURN PREDICTION - TRAINING REPORT (PHASE 4)",
        "=" * 80,
        "",
        "1. TRAINING ARCHITECTURE & REPRODUCIBILITY",
        "-" * 80,
        f"Source Dataset         : data/customer_churn.csv (2,000 rows x 21 columns)",
        f"Random State           : {random_state} (applied to train_test_split, StratifiedKFold, and estimators)",
        f"Training / Test Split  : {train_shape[0]} train / {test_shape[0]} test (stratified 80:20)",
        "Pipeline Design        : sklearn.pipeline.Pipeline([('preprocessor', ColumnTransformer), ('classifier', Estimator)])",
        "Class Imbalance Handling: class_weight='balanced' on both LogisticRegression and RandomForestClassifier",
        "",
        "2. MODEL CONFIGURATIONS",
        "-" * 80,
        "1) Logistic Regression : C=1.0, max_iter=1000, solver='lbfgs', class_weight='balanced', random_state=42",
        "2) Random Forest       : n_estimators=200, max_depth=10, min_samples_split=10, min_samples_leaf=4, class_weight='balanced', random_state=42",
        "",
        "3. CROSS-VALIDATION VS HOLDOUT SUMMARY",
        "-" * 80,
        f"Logistic Regression    : CV ROC-AUC={lr_res.cv_summary['ROC-AUC'][0]:.4f} | Test ROC-AUC={lr_res.metrics['ROC-AUC']:.4f} | Test Recall={lr_res.metrics['Recall']:.4f} | Test F1={lr_res.metrics['F1-score']:.4f}",
        f"Random Forest          : CV ROC-AUC={rf_res.cv_summary['ROC-AUC'][0]:.4f} | Test ROC-AUC={rf_res.metrics['ROC-AUC']:.4f} | Test Recall={rf_res.metrics['Recall']:.4f} | Test F1={rf_res.metrics['F1-score']:.4f}",
        "",
        "4. BEST MODEL SELECTION",
        "-" * 80,
        f"Winner                 : {best_name}",
        selection_reason,
        "",
        "5. SAVED ARTIFACTS",
        "-" * 80,
        "- models/preprocessor.pkl",
        "- models/logistic_regression.pkl",
        "- models/random_forest.pkl",
        "- models/best_model.pkl",
        "- results/model_comparison.csv",
        "- results/model_evaluation_report.txt",
        "- results/training_report.txt",
        "- results/charts/09_confusion_matrix_logistic_regression.png",
        "- results/charts/10_confusion_matrix_random_forest.png",
        "- results/charts/11_roc_curve_comparison.png",
        "- results/charts/12_precision_recall_comparison.png",
        "- results/charts/13_model_performance_comparison.png",
        "- results/charts/14_cv_score_comparison.png",
        "",
        "6. LIMITATIONS OF SYNTHETIC DATA",
        "-" * 80,
        "- Data was generated from a parametric probability distribution rather than real billing logs,",
        "  which can favor smooth linear/additive decision boundaries (such as Logistic Regression)",
        "  over complex non-linear interactions found in real-world telecom operations.",
        "- Real customer churn is affected by macroeconomic factors, competitor promotions, network",
        "  outages, and customer support sentiment not explicitly captured in the 21-column schema.",
        "- Performance metrics reflect generalization to this synthetic distribution and should be",
        "  re-validated before production deployment on live enterprise customer records.",
        "=" * 80,
    ]
    training_report_path.write_text("\n".join(training_lines) + "\n", encoding="utf-8")

    return {
        "model_comparison_csv": comparison_csv_path,
        "model_evaluation_report": eval_report_path,
        "training_report": training_report_path,
    }


def train_and_evaluate_models(
    data_path: Path = DEFAULT_DATA_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> TrainingRunResult:
    """
    Train, cross-validate, evaluate, compare, and persist churn classification models.

    Parameters
    ----------
    data_path : Path
        Path to `data/customer_churn.csv`.
    models_dir : Path
        Directory where serialized model and preprocessor `.pkl` files are saved.
    results_dir : Path
        Directory where CSV comparison and evaluation/training reports are saved.
    charts_dir : Path
        Directory where Royal Luxe evaluation PNG charts are saved.
    test_size : float, default=0.2
        Fraction of samples held out for final evaluation.
    random_state : int, default=42
        Fixed random seed for deterministic splitting, CV, and model training.
    save_artifacts : bool, default=True
        Whether to write `.pkl` artifacts, reports, and charts to disk.

    Returns
    -------
    TrainingRunResult
        Complete metrics, fitted pipelines, comparison table, and artifact paths.
    """
    df = load_raw_data(data_path)
    X, y, numerical_features, categorical_features = prepare_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidate_pipelines = _build_candidate_pipelines(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        random_state=random_state,
    )

    model_results: dict[str, ModelEvaluationResult] = {}
    for name, pipeline in candidate_pipelines.items():
        model_results[name] = _evaluate_single_model(
            name=name,
            pipeline=pipeline,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            cv=cv,
        )

    comparison_df = pd.DataFrame(
        {
            "Metric": METRIC_ORDER,
            "Logistic Regression": [model_results["Logistic Regression"].metrics[m] for m in METRIC_ORDER],
            "Random Forest": [model_results["Random Forest"].metrics[m] for m in METRIC_ORDER],
        }
    )

    best_model_name, selection_scores, selection_reason = _select_best_model(model_results)

    saved_models: dict[str, Path] = {}
    saved_reports: dict[str, Path] = {}
    saved_charts: list[Path] = []

    if save_artifacts:
        models_dir.mkdir(parents=True, exist_ok=True)
        lr_path = models_dir / "logistic_regression.pkl"
        rf_path = models_dir / "random_forest.pkl"
        best_path = models_dir / "best_model.pkl"
        prep_path = models_dir / "preprocessor.pkl"

        joblib.dump(model_results["Logistic Regression"].pipeline, lr_path)
        joblib.dump(model_results["Random Forest"].pipeline, rf_path)
        joblib.dump(model_results[best_model_name].pipeline, best_path)
        joblib.dump(
            model_results[best_model_name].pipeline.named_steps["preprocessor"],
            prep_path,
        )

        saved_models = {
            "logistic_regression": lr_path,
            "random_forest": rf_path,
            "best_model": best_path,
            "preprocessor": prep_path,
        }

        saved_reports = _write_reports(
            results_dir=results_dir,
            train_shape=X_train.shape,
            test_shape=X_test.shape,
            results=model_results,
            comparison_df=comparison_df,
            best_name=best_model_name,
            selection_scores=selection_scores,
            selection_reason=selection_reason,
            random_state=random_state,
        )
        saved_charts = _generate_phase4_charts(model_results, y_test, charts_dir)

    return TrainingRunResult(
        train_shape=X_train.shape,
        test_shape=X_test.shape,
        model_results=model_results,
        comparison_df=comparison_df,
        best_model_name=best_model_name,
        selection_scores=selection_scores,
        selection_reason=selection_reason,
        saved_models=saved_models,
        saved_reports=saved_reports,
        saved_charts=saved_charts,
    )


if __name__ == "__main__":
    run_output = train_and_evaluate_models()
    print("Model Training & Evaluation Complete")
    print(f"Best Model: {run_output.best_model_name}")
    print("\nHoldout Comparison:")
    print(run_output.comparison_df.round(4).to_string(index=False))
