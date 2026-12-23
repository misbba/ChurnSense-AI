"""
Synthetic Customer Churn Dataset Generator and Exploratory Visualization Module.

Generates a reproducible, realistic synthetic telecom customer churn dataset
of 2,000 records, exports a comprehensive dataset inspection report, and
produces Phase 2 exploratory visualizations styled with the Royal Luxe
Analytics color palette.

Disclaimer: All records produced by this module are synthetically generated
for educational and machine learning prototyping purposes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Royal Luxe Analytics Palette (strictly enforced)
PALETTE = {
    "deep_burgundy": "#351525",
    "wine": "#57263D",
    "dusty_rose": "#A65D78",
    "champagne_gold": "#C6A15B",
    "warm_ivory": "#F5EFE7",
    "soft_beige": "#E6D8CE",
}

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "customer_churn.csv"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "results" / "dataset_report.txt"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "results" / "charts"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute the logistic sigmoid function safely."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _sample_internet_addon(
    rng: np.random.Generator,
    internet_service: np.ndarray,
    base_prob: np.ndarray,
) -> np.ndarray:
    """Sample an internet-dependent add-on feature ('Yes', 'No', or 'No internet service')."""
    has_internet = internet_service != "No"
    draws = rng.random(len(internet_service)) < np.clip(base_prob, 0.05, 0.95)
    return np.where(has_internet, np.where(draws, "Yes", "No"), "No internet service")


def generate_churn_dataframe(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a realistic synthetic telecom customer churn DataFrame.

    Parameters
    ----------
    n_samples : int, default=2000
        Exact number of customer records to generate.
    random_state : int, default=42
        Random seed for deterministic reproducibility.

    Returns
    -------
    pd.DataFrame
        Synthetic telecom customer churn dataset with 21 columns.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer.")

    rng = np.random.default_rng(random_state)

    customer_ids = np.array([f"CUST-{idx:04d}" for idx in range(1, n_samples + 1)])
    gender = rng.choice(["Male", "Female"], size=n_samples, p=[0.505, 0.495])
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])

    partner_prob = np.where(senior_citizen == 1, 0.56, 0.47)
    partner = np.where(rng.random(n_samples) < partner_prob, "Yes", "No")

    dependents_prob = np.where(
        (partner == "Yes") & (senior_citizen == 0),
        0.52,
        np.where(partner == "Yes", 0.18, 0.12),
    )
    dependents = np.where(rng.random(n_samples) < dependents_prob, "Yes", "No")

    # Mix of newer short-tenure subscribers and established long-term customers
    tenure_short = rng.integers(1, 19, size=n_samples)
    tenure_mid = rng.integers(12, 55, size=n_samples)
    tenure_long = rng.integers(45, 73, size=n_samples)
    segment = rng.choice([0, 1, 2], size=n_samples, p=[0.38, 0.34, 0.28])
    tenure = np.where(segment == 0, tenure_short, np.where(segment == 1, tenure_mid, tenure_long))
    tenure = np.clip(tenure + np.where(senior_citizen == 1, 3, 0), 1, 72).astype(int)

    # Contract type correlates strongly with tenure
    contract = np.empty(n_samples, dtype=object)
    for i in range(n_samples):
        if tenure[i] <= 12:
            probs = [0.80, 0.15, 0.05]
        elif tenure[i] <= 36:
            probs = [0.52, 0.31, 0.17]
        else:
            probs = [0.22, 0.34, 0.44]
        contract[i] = rng.choice(["Month-to-month", "One year", "Two year"], p=probs)

    # Services: every customer has at least phone or internet service
    phone_service = np.where(rng.random(n_samples) < 0.90, "Yes", "No")

    internet_service = np.empty(n_samples, dtype=object)
    for i in range(n_samples):
        if phone_service[i] == "No":
            # Phone-less customers still subscribe to internet (primarily DSL)
            internet_service[i] = rng.choice(["DSL", "Fiber optic"], p=[0.78, 0.22])
        else:
            if senior_citizen[i] == 1:
                internet_service[i] = rng.choice(
                    ["DSL", "Fiber optic", "No"], p=[0.30, 0.56, 0.14]
                )
            else:
                internet_service[i] = rng.choice(
                    ["DSL", "Fiber optic", "No"], p=[0.33, 0.43, 0.24]
                )

    multiple_lines_prob = np.where(tenure > 24, 0.56, 0.34)
    multiple_lines = np.where(
        phone_service == "Yes",
        np.where(rng.random(n_samples) < multiple_lines_prob, "Yes", "No"),
        "No phone service",
    )

    tenure_factor = tenure / 72.0
    is_fiber = (internet_service == "Fiber optic").astype(float)

    online_security = _sample_internet_addon(
        rng, internet_service, 0.26 + 0.28 * tenure_factor - 0.06 * is_fiber
    )
    online_backup = _sample_internet_addon(
        rng, internet_service, 0.30 + 0.26 * tenure_factor + 0.04 * is_fiber
    )
    device_protection = _sample_internet_addon(
        rng, internet_service, 0.28 + 0.25 * tenure_factor + 0.06 * is_fiber
    )
    tech_support = _sample_internet_addon(
        rng, internet_service, 0.25 + 0.27 * tenure_factor - 0.05 * is_fiber
    )
    streaming_tv = _sample_internet_addon(
        rng, internet_service, 0.32 + 0.22 * is_fiber + 0.08 * tenure_factor
    )
    streaming_movies = _sample_internet_addon(
        rng, internet_service, 0.33 + 0.22 * is_fiber + 0.08 * tenure_factor
    )

    paperless_prob = np.where(
        internet_service == "Fiber optic",
        0.72,
        np.where(internet_service == "DSL", 0.56, 0.34),
    )
    paperless_billing = np.where(rng.random(n_samples) < paperless_prob, "Yes", "No")

    payment_methods = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    payment_method = np.empty(n_samples, dtype=object)
    for i in range(n_samples):
        if contract[i] == "Month-to-month" and paperless_billing[i] == "Yes":
            probs = [0.48, 0.14, 0.19, 0.19]
        elif contract[i] == "Two year":
            probs = [0.16, 0.18, 0.33, 0.33]
        else:
            probs = [0.30, 0.24, 0.23, 0.23]
        payment_method[i] = rng.choice(payment_methods, p=probs)

    # MonthlyCharges derived logically from subscribed services + realistic plan noise
    monthly_charges = np.zeros(n_samples, dtype=float)
    monthly_charges += np.where(phone_service == "Yes", 20.0, 0.0)
    monthly_charges += np.where(multiple_lines == "Yes", 6.5, 0.0)
    monthly_charges += np.where(
        internet_service == "DSL",
        25.0,
        np.where(internet_service == "Fiber optic", 50.0, 0.0),
    )
    monthly_charges += np.where(online_security == "Yes", 6.0, 0.0)
    monthly_charges += np.where(online_backup == "Yes", 6.0, 0.0)
    monthly_charges += np.where(device_protection == "Yes", 6.5, 0.0)
    monthly_charges += np.where(tech_support == "Yes", 6.5, 0.0)
    monthly_charges += np.where(streaming_tv == "Yes", 10.0, 0.0)
    monthly_charges += np.where(streaming_movies == "Yes", 10.0, 0.0)
    monthly_charges += rng.normal(loc=0.0, scale=2.2, size=n_samples)
    monthly_charges = np.round(np.clip(monthly_charges, 18.25, 118.75), 2)

    # TotalCharges logically tied to tenure * MonthlyCharges with modest historical variation
    rate_variation = np.where(tenure == 1, 1.0, rng.uniform(0.94, 1.06, size=n_samples))
    charge_jitter = np.where(tenure == 1, 0.0, rng.normal(0.0, 2.5, size=n_samples))
    total_charges = tenure * monthly_charges * rate_variation + charge_jitter
    total_charges = np.maximum(total_charges, 0.85 * tenure * monthly_charges)
    total_charges = np.round(total_charges, 2)

    # Realistic churn propensity model with latent noise (prevents artificial perfection)
    logit = np.full(n_samples, -1.25, dtype=float)
    logit += np.where(
        contract == "Month-to-month",
        1.15,
        np.where(contract == "One year", -0.35, -1.35),
    )
    logit += -0.032 * tenure
    logit += np.where(
        internet_service == "Fiber optic",
        0.75,
        np.where(internet_service == "DSL", 0.05, -0.85),
    )
    logit += np.where(payment_method == "Electronic check", 0.48, -0.10)
    logit += np.where(paperless_billing == "Yes", 0.25, -0.10)
    logit += 0.011 * (monthly_charges - 60.0)
    logit += np.where(online_security == "No", 0.30, 0.0)
    logit += np.where(tech_support == "No", 0.28, 0.0)
    logit += np.where(senior_citizen == 1, 0.32, 0.0)
    logit += np.where(partner == "No", 0.16, -0.08)
    logit += np.where(dependents == "No", 0.14, -0.12)
    logit += rng.normal(loc=0.0, scale=0.55, size=n_samples)

    churn_prob = _sigmoid(logit)
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )

    return df[REQUIRED_COLUMNS]


def create_dataset_report(df: pd.DataFrame, report_path: Path) -> Path:
    """
    Generate a detailed plain-text dataset summary report.

    Parameters
    ----------
    df : pd.DataFrame
        Generated customer churn dataset.
    report_path : Path
        Destination file path for the report.

    Returns
    -------
    Path
        Path to the saved report file.
    """
    report_path.parent.mkdir(parents=True, exist_ok=True)

    total_records, total_columns = df.shape
    duplicate_count = int(df.duplicated().sum())
    missing_counts = df.isna().sum()

    churn_counts = df["Churn"].value_counts()
    churn_yes = int(churn_counts.get("Yes", 0))
    churn_no = int(churn_counts.get("No", 0))
    churn_yes_pct = (churn_yes / total_records) * 100.0
    churn_no_pct = (churn_no / total_records) * 100.0

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

    lines: list[str] = [
        "=" * 76,
        "CUSTOMER CHURN PREDICTION - DATASET INFORMATION REPORT",
        "=" * 76,
        "Disclaimer: This dataset is synthetically generated using Python, Pandas,",
        "and NumPy with fixed random seed reproducibility for ML experimentation.",
        "",
        "1. DATASET OVERVIEW",
        "-" * 76,
        f"Total Records      : {total_records}",
        f"Total Columns      : {total_columns}",
        f"Duplicate Records  : {duplicate_count}",
        f"Total Missing Cells: {int(missing_counts.sum())}",
        "",
        "2. COLUMN NAMES & DATA TYPES",
        "-" * 76,
    ]

    for idx, col in enumerate(df.columns, start=1):
        lines.append(
            f"{idx:2d}. {col:<20s} | dtype: {str(df[col].dtype):<10s} | missing: {int(missing_counts[col])}"
        )

    lines.extend(
        [
            "",
            "3. MISSING VALUE COUNTS",
            "-" * 76,
            missing_counts.to_string(),
            "",
            "4. TARGET VARIABLE DISTRIBUTION (Churn)",
            "-" * 76,
            f"Churn = Yes : {churn_yes:4d} ({churn_yes_pct:.2f}%)",
            f"Churn = No  : {churn_no:4d} ({churn_no_pct:.2f}%)",
            "",
            "5. NUMERICAL FEATURE SUMMARY",
            "-" * 76,
            df[numeric_cols].describe().round(2).to_string(),
            "",
            "6. CATEGORICAL FEATURE SUMMARY",
            "-" * 76,
        ]
    )

    for col in categorical_cols:
        if col == "customerID":
            lines.append(
                f"{col}: {df[col].nunique()} unique IDs (sample: {df[col].iloc[0]} .. {df[col].iloc[-1]})"
            )
            continue
        counts = df[col].value_counts()
        parts = [f"{val}: {cnt} ({cnt / total_records * 100:.1f}%)" for val, cnt in counts.items()]
        lines.append(f"{col}: " + " | ".join(parts))

    lines.append("=" * 76)

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def _apply_royal_luxe_style() -> None:
    """Configure global Matplotlib and Seaborn styling using Royal Luxe Analytics."""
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
    """Apply subtle Royal Luxe grid and clean border styling to an Axes object."""
    ax.set_facecolor(PALETTE["warm_ivory"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["wine"])
    ax.spines["bottom"].set_color(PALETTE["wine"])
    ax.grid(axis="y", color=PALETTE["soft_beige"], linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)


def _annotate_bars(ax: plt.Axes, total: int | None = None) -> None:
    """Add crisp count (and optional percentage) annotations above bar patches."""
    for patch in ax.patches:
        height = patch.get_height()
        if height <= 0:
            continue
        label = f"{int(round(height)):,}"
        if total:
            label = f"{int(round(height)):,}\n({height / total * 100:.1f}%)"
        ax.annotate(
            label,
            (patch.get_x() + patch.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["deep_burgundy"],
            xytext=(0, 4),
            textcoords="offset points",
        )


def generate_eda_charts(df: pd.DataFrame, charts_dir: Path) -> list[Path]:
    """
    Generate and save all 8 Phase 2 exploratory data analysis charts.

    Parameters
    ----------
    df : pd.DataFrame
        Customer churn DataFrame.
    charts_dir : Path
        Output directory where PNG charts are saved.

    Returns
    -------
    list[Path]
        List of generated chart file paths.
    """
    charts_dir.mkdir(parents=True, exist_ok=True)
    _apply_royal_luxe_style()

    saved_paths: list[Path] = []
    n_total = len(df)
    churn_palette = {"No": PALETTE["wine"], "Yes": PALETTE["champagne_gold"]}

    # 1. Churn distribution
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    order = ["No", "Yes"]
    sns.countplot(
        data=df,
        x="Churn",
        order=order,
        hue="Churn",
        palette=churn_palette,
        legend=False,
        ax=ax,
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
    )
    _style_axes(ax)
    _annotate_bars(ax, total=n_total)
    ax.set_title("Customer Churn Distribution", pad=14)
    ax.set_xlabel("Churn Status")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, df["Churn"].value_counts().max() * 1.18)
    path = charts_dir / "01_churn_distribution.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 2. Gender distribution
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    gender_palette = {"Female": PALETTE["dusty_rose"], "Male": PALETTE["deep_burgundy"]}
    sns.countplot(
        data=df,
        x="gender",
        order=["Female", "Male"],
        hue="gender",
        palette=gender_palette,
        legend=False,
        ax=ax,
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
    )
    _style_axes(ax)
    _annotate_bars(ax, total=n_total)
    ax.set_title("Customer Gender Distribution", pad=14)
    ax.set_xlabel("Gender")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, df["gender"].value_counts().max() * 1.18)
    path = charts_dir / "02_gender_distribution.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 3. Customer tenure distribution
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    sns.histplot(
        data=df,
        x="tenure",
        bins=24,
        kde=True,
        color=PALETTE["wine"],
        edgecolor=PALETTE["warm_ivory"],
        line_kws={"color": PALETTE["champagne_gold"], "linewidth": 2.2},
        ax=ax,
    )
    _style_axes(ax)
    mean_tenure = df["tenure"].mean()
    ax.axvline(
        mean_tenure,
        color=PALETTE["deep_burgundy"],
        linestyle="--",
        linewidth=1.6,
        label=f"Mean Tenure: {mean_tenure:.1f} mos",
    )
    ax.legend(
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["champagne_gold"],
    )
    ax.set_title("Customer Tenure Distribution (Months)", pad=14)
    ax.set_xlabel("Tenure (Months)")
    ax.set_ylabel("Customer Count")
    path = charts_dir / "03_tenure_distribution.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 4. Monthly charges distribution
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    sns.histplot(
        data=df,
        x="MonthlyCharges",
        bins=24,
        kde=True,
        color=PALETTE["dusty_rose"],
        edgecolor=PALETTE["warm_ivory"],
        line_kws={"color": PALETTE["deep_burgundy"], "linewidth": 2.2},
        ax=ax,
    )
    _style_axes(ax)
    mean_charge = df["MonthlyCharges"].mean()
    ax.axvline(
        mean_charge,
        color=PALETTE["champagne_gold"],
        linestyle="--",
        linewidth=1.8,
        label=f"Mean Charge: ${mean_charge:.2f}",
    )
    ax.legend(
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["wine"],
    )
    ax.set_title("Monthly Charges Distribution", pad=14)
    ax.set_xlabel("Monthly Charges ($)")
    ax.set_ylabel("Customer Count")
    path = charts_dir / "04_monthly_charges_distribution.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 5. Contract type distribution
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    contract_order = ["Month-to-month", "One year", "Two year"]
    contract_palette = {
        "Month-to-month": PALETTE["deep_burgundy"],
        "One year": PALETTE["wine"],
        "Two year": PALETTE["champagne_gold"],
    }
    sns.countplot(
        data=df,
        x="Contract",
        order=contract_order,
        hue="Contract",
        palette=contract_palette,
        legend=False,
        ax=ax,
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=1.0,
    )
    _style_axes(ax)
    _annotate_bars(ax, total=n_total)
    ax.set_title("Contract Type Distribution", pad=14)
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Number of Customers")
    ax.set_ylim(0, df["Contract"].value_counts().max() * 1.18)
    path = charts_dir / "05_contract_distribution.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 6. Churn by contract type
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    sns.countplot(
        data=df,
        x="Contract",
        order=contract_order,
        hue="Churn",
        hue_order=["No", "Yes"],
        palette=churn_palette,
        ax=ax,
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=0.9,
    )
    _style_axes(ax)
    _annotate_bars(ax)
    ax.legend(
        title="Churn",
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["champagne_gold"],
    )
    ax.set_title("Churn by Contract Type", pad=14)
    ax.set_xlabel("Contract Type")
    ax.set_ylabel("Number of Customers")
    max_contract_group = df.groupby(["Contract", "Churn"]).size().max()
    ax.set_ylim(0, max_contract_group * 1.16)
    path = charts_dir / "06_churn_by_contract.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 7. Churn by internet service
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    internet_order = ["DSL", "Fiber optic", "No"]
    sns.countplot(
        data=df,
        x="InternetService",
        order=internet_order,
        hue="Churn",
        hue_order=["No", "Yes"],
        palette=churn_palette,
        ax=ax,
        edgecolor=PALETTE["deep_burgundy"],
        linewidth=0.9,
    )
    _style_axes(ax)
    _annotate_bars(ax)
    ax.legend(
        title="Churn",
        frameon=True,
        facecolor=PALETTE["soft_beige"],
        edgecolor=PALETTE["champagne_gold"],
    )
    ax.set_title("Churn by Internet Service Type", pad=14)
    ax.set_xlabel("Internet Service")
    ax.set_ylabel("Number of Customers")
    max_internet_group = df.groupby(["InternetService", "Churn"]).size().max()
    ax.set_ylim(0, max_internet_group * 1.16)
    path = charts_dir / "07_churn_by_internet_service.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    # 8. Correlation heatmap (numerical features + binary Churn indicator)
    corr_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
    corr_df["ChurnNumeric"] = (df["Churn"] == "Yes").astype(int)
    corr_matrix = corr_df.corr()

    royal_cmap = LinearSegmentedColormap.from_list(
        "royal_luxe_corr",
        [
            PALETTE["champagne_gold"],
            PALETTE["soft_beige"],
            PALETTE["warm_ivory"],
            PALETTE["dusty_rose"],
            PALETTE["wine"],
            PALETTE["deep_burgundy"],
        ],
    )

    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap=royal_cmap,
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=1.2,
        linecolor=PALETTE["warm_ivory"],
        cbar_kws={"shrink": 0.82},
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Heatmap", pad=14)
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    path = charts_dir / "08_correlation_heatmap.png"
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["warm_ivory"])
    plt.close(fig)
    saved_paths.append(path)

    return saved_paths


def generate_churn_dataset(
    n_samples: int = 2000,
    random_state: int = 42,
    output_path: Path | None = None,
    report_path: Path | None = None,
    charts_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Generate, save, document, and visualize the synthetic customer churn dataset.

    Parameters
    ----------
    n_samples : int, default=2000
        Number of synthetic customer records to generate.
    random_state : int, default=42
        Fixed random seed for reproducibility.
    output_path : Path | None, default=None
        CSV destination path. Defaults to `data/customer_churn.csv`.
    report_path : Path | None, default=None
        Text report destination path. Defaults to `results/dataset_report.txt`.
    charts_dir : Path | None, default=None
        Directory for EDA charts. Defaults to `results/charts/`.

    Returns
    -------
    pd.DataFrame
        Generated customer churn DataFrame.
    """
    csv_target = output_path or DEFAULT_DATA_PATH
    report_target = report_path or DEFAULT_REPORT_PATH
    charts_target = charts_dir or DEFAULT_CHARTS_DIR

    csv_target.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataframe(n_samples=n_samples, random_state=random_state)
    df.to_csv(csv_target, index=False)

    create_dataset_report(df, report_target)
    generate_eda_charts(df, charts_target)

    return df


if __name__ == "__main__":
    generated_df = generate_churn_dataset()
    churn_summary = generated_df["Churn"].value_counts().to_dict()
    print(f"Dataset saved to: {DEFAULT_DATA_PATH}")
    print(f"Report saved to : {DEFAULT_REPORT_PATH}")
    print(f"Charts saved in : {DEFAULT_CHARTS_DIR}")
    print(f"Shape           : {generated_df.shape}")
    print(f"Churn counts    : {churn_summary}")
