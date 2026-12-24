"""
ChurnSense AI – Customer Churn Prediction Dashboard (Royal Luxe Analytics).

Interactive Streamlit application for Phase 5:
- Overview & executive KPIs
- Customer Churn Prediction using `models/best_model.pkl`
- Interactive Customer Analytics with live filtering
- Model Performance & Comparison (Logistic Regression vs Random Forest)
- Project Information & Synthetic Data Disclaimer
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    CATEGORICAL_ALLOWED_VALUES,
    DEFAULT_BEST_MODEL_PATH,
    load_best_model,
    predict_churn,
)
from src.preprocess import DEFAULT_DATA_PATH, load_raw_data, prepare_features_and_target

# Strictly enforced Royal Luxe Analytics color palette
PALETTE = {
    "deep_burgundy": "#351525",
    "wine": "#57263D",
    "dusty_rose": "#A65D78",
    "champagne_gold": "#C6A15B",
    "warm_ivory": "#F5EFE7",
    "soft_beige": "#E6D8CE",
}

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
CHARTS_DIR = RESULTS_DIR / "charts"
ASSETS_DIR = PROJECT_ROOT / "assets"
FULL_LOGO_PATH = ASSETS_DIR / "churnsense_full_logo.png"
ICON_LOGO_PATH = ASSETS_DIR / "churnsense_icon.png"
FAVICON_PATH = ASSETS_DIR / "favicon.png"

st.set_page_config(
    page_title="ChurnSense AI | Customer Churn Analytics",
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.is_file() else "◆",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_royal_luxe_css() -> None:
    """Inject refined Royal Luxe Analytics CSS styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["warm_ivory"]};
            color: {PALETTE["deep_burgundy"]};
            font-family: "Segoe UI", "Inter", sans-serif;
        }}
        [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h4 {{
            color: {PALETTE["deep_burgundy"]} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {PALETTE["warm_ivory"]};
        }}
        [data-testid="stSidebar"] {{
            background-color: {PALETTE["deep_burgundy"]};
            color: {PALETTE["warm_ivory"]};
            border-right: 2px solid {PALETTE["champagne_gold"]};
        }}
        [data-testid="stSidebar"] * {{
            color: {PALETTE["warm_ivory"]};
        }}
        [data-testid="stSidebar"] .stRadio > div {{
            gap: 0.35rem;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] label {{
            background-color: rgba(87, 38, 61, 0.45);
            border: 1px solid rgba(198, 161, 91, 0.25);
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            transition: all 0.2s ease;
        }}
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: {PALETTE["wine"]};
            border-color: {PALETTE["champagne_gold"]};
        }}
        [data-testid="stAppDeployButton"] {{
            display: none;
        }}
        h1, h2, h3 {{
            color: {PALETTE["deep_burgundy"]};
            font-family: "Georgia", "Times New Roman", serif;
            letter-spacing: -0.01em;
        }}
        .hero-banner {{
            display: flex;
            align-items: center;
            gap: 1.35rem;
            background: linear-gradient(135deg, {PALETTE["deep_burgundy"]} 0%, {PALETTE["wine"]} 100%);
            color: {PALETTE["warm_ivory"]};
            padding: 1.4rem 1.85rem;
            border-radius: 14px;
            border-left: 5px solid {PALETTE["champagne_gold"]};
            box-shadow: 0 8px 22px rgba(53, 21, 37, 0.14);
            margin-bottom: 1.4rem;
        }}
        .hero-icon-box {{
            flex-shrink: 0;
            width: 86px;
            height: 86px;
            background-color: {PALETTE["warm_ivory"]};
            border: 2px solid {PALETTE["champagne_gold"]};
            border-radius: 14px;
            padding: 7px;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.18);
        }}
        .hero-icon-box img {{
            display: block;
            width: 100%;
            height: 100%;
            object-fit: contain;
        }}
        .hero-text {{
            flex: 1;
            min-width: 0;
        }}
        .sidebar-logo-card {{
            background-color: {PALETTE["warm_ivory"]};
            border: 1.5px solid {PALETTE["champagne_gold"]};
            border-radius: 14px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.22);
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .sidebar-logo-card img {{
            display: block;
            width: 100%;
            max-width: 215px;
            height: auto;
            object-fit: contain;
        }}
        .hero-banner h1 {{
            color: {PALETTE["warm_ivory"]};
            margin: 0 0 0.4rem 0;
            font-size: 1.95rem;
        }}
        .hero-banner p {{
            color: {PALETTE["soft_beige"]};
            margin: 0;
            font-size: 0.98rem;
            line-height: 1.5;
        }}
        .hero-tag {{
            display: inline-block;
            color: {PALETTE["champagne_gold"]};
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}
        .kpi-card {{
            background-color: {PALETTE["soft_beige"]};
            border-top: 4px solid {PALETTE["champagne_gold"]};
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 4px 14px rgba(53, 21, 37, 0.08);
            margin-bottom: 0.75rem;
        }}
        .kpi-label {{
            font-size: 0.80rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE["wine"]};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {PALETTE["deep_burgundy"]};
            font-family: "Segoe UI", "Inter", Arial, sans-serif;
            font-variant-numeric: lining-nums tabular-nums;
            font-feature-settings: "lnum" 1, "tnum" 1;
            vertical-align: baseline;
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.82rem;
            color: {PALETTE["wine"]};
            margin-top: 0.25rem;
        }}
        .luxe-card {{
            background-color: {PALETTE["soft_beige"]};
            border: 1px solid rgba(198, 161, 91, 0.55);
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 4px 14px rgba(53, 21, 37, 0.07);
            margin-bottom: 1rem;
        }}
        .luxe-card h4 {{
            color: {PALETTE["deep_burgundy"]};
            margin: 0 0 0.45rem 0;
            font-family: "Georgia", serif;
        }}
        .luxe-card p {{
            color: {PALETTE["wine"]};
            margin: 0;
            font-size: 0.93rem;
            line-height: 1.5;
        }}
        .prediction-banner {{
            border-radius: 14px;
            padding: 1.35rem 1.6rem;
            border: 2px solid {PALETTE["champagne_gold"]};
            box-shadow: 0 8px 20px rgba(53, 21, 37, 0.12);
            margin-top: 0.8rem;
            margin-bottom: 1rem;
        }}
        .stButton > button, .stFormSubmitButton > button {{
            background-color: {PALETTE["deep_burgundy"]};
            color: {PALETTE["warm_ivory"]};
            border: 1px solid {PALETTE["champagne_gold"]};
            border-radius: 10px;
            padding: 0.55rem 1.35rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }}
        .stButton > button:hover, .stFormSubmitButton > button:hover {{
            background-color: {PALETTE["wine"]};
            color: {PALETTE["warm_ivory"]};
            border-color: {PALETTE["champagne_gold"]};
        }}
        @media (max-width: 640px) {{
            .hero-banner {{
                flex-direction: column;
                align-items: flex-start;
                gap: 0.9rem;
                padding: 1.15rem 1.25rem;
            }}
            .hero-icon-box {{
                width: 68px;
                height: 68px;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _plotly_luxe_layout(fig: go.Figure, title: str, height: int = 410) -> go.Figure:
    """Apply consistent Royal Luxe Analytics styling to any Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Georgia, serif", size=17, color=PALETTE["deep_burgundy"]),
            x=0.02,
        ),
        paper_bgcolor=PALETTE["warm_ivory"],
        plot_bgcolor=PALETTE["warm_ivory"],
        font=dict(family="Segoe UI, sans-serif", size=12, color=PALETTE["deep_burgundy"]),
        height=height,
        margin=dict(l=48, r=28, t=58, b=48),
        legend=dict(
            bgcolor=PALETTE["soft_beige"],
            bordercolor=PALETTE["champagne_gold"],
            borderwidth=1,
            font=dict(color=PALETTE["deep_burgundy"]),
            title=dict(font=dict(color=PALETTE["deep_burgundy"])),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=PALETTE["wine"],
        tickfont=dict(color=PALETTE["deep_burgundy"]),
        title_font=dict(color=PALETTE["deep_burgundy"]),
    )
    fig.update_yaxes(
        gridcolor=PALETTE["soft_beige"],
        linecolor=PALETTE["wine"],
        tickfont=dict(color=PALETTE["deep_burgundy"]),
        title_font=dict(color=PALETTE["deep_burgundy"]),
    )
    return fig


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load the existing Phase 2 customer churn dataset."""
    return load_raw_data(DEFAULT_DATA_PATH)


@st.cache_resource(show_spinner=False)
def get_best_model() -> Any:
    """Load the trained best model pipeline (`models/best_model.pkl`)."""
    return load_best_model(DEFAULT_BEST_MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_comparison_table() -> pd.DataFrame:
    """Load saved holdout comparison table (`results/model_comparison.csv`)."""
    comp_path = RESULTS_DIR / "model_comparison.csv"
    if not comp_path.is_file():
        raise FileNotFoundError(f"Comparison file not found: {comp_path}")
    return pd.read_csv(comp_path)


@st.cache_data(show_spinner=False)
def get_holdout_evaluation_details() -> dict[str, Any]:
    """
    Evaluate the pre-trained Logistic Regression and Random Forest `.pkl`
    artifacts on the untouched 20% holdout split for interactive charts.
    Does not retrain or modify any saved models.
    """
    df = load_raw_data(DEFAULT_DATA_PATH)
    X, y, _, _ = prepare_features_and_target(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    lr_model = joblib.load(MODELS_DIR / "logistic_regression.pkl")
    rf_model = joblib.load(MODELS_DIR / "random_forest.pkl")

    details: dict[str, Any] = {"y_test": y_test.to_numpy()}
    for label, model in (("Logistic Regression", lr_model), ("Random Forest", rf_model)):
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_proba)
        details[label] = {
            "metrics": {
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "Recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "F1-score": float(f1_score(y_test, y_pred, zero_division=0)),
                "ROC-AUC": float(roc_auc_score(y_test, y_proba)),
            },
            "cm": confusion_matrix(y_test, y_pred),
            "fpr": fpr,
            "tpr": tpr,
            "pr_prec": pr_prec,
            "pr_rec": pr_rec,
            "ap": float(average_precision_score(y_test, y_proba)),
        }
    return details


@st.cache_data(show_spinner=False)
def _load_image_base64(image_path: str) -> str:
    """Read an image file and return its base64-encoded payload."""
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def render_kpi_card(label: str, value: str, subtitle: str) -> None:
    """Render a styled Royal Luxe KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(tag: str, title: str, subtitle: str) -> None:
    """Render the Royal Luxe hero banner with the symbol-only icon on the left."""
    icon_html = ""
    if ICON_LOGO_PATH.is_file():
        icon_b64 = _load_image_base64(str(ICON_LOGO_PATH))
        icon_html = (
            f'<div class="hero-icon-box">'
            f'<img src="data:image/png;base64,{icon_b64}" alt="ChurnSense AI Symbol" />'
            f"</div>"
        )
    st.markdown(
        f"""
        <div class="hero-banner">
            {icon_html}
            <div class="hero-text">
                <div class="hero-tag">{tag}</div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_page(df: pd.DataFrame) -> None:
    """Section A: Overview with KPIs, churn distribution, and key business insights."""
    render_hero(
        "ChurnSense AI • Executive Overview",
        "Customer Churn Prediction Using Machine Learning",
        "Predictive customer retention intelligence built on a 2,000-customer telecom portfolio "
        "using a leak-free Logistic Regression pipeline (ROC-AUC 0.9106, Recall 81.54%).",
    )

    total_customers = len(df)
    churned_count = int((df["Churn"] == "Yes").sum())
    retained_count = int((df["Churn"] == "No").sum())
    churn_rate = (churned_count / total_customers) * 100.0
    retention_rate = (retained_count / total_customers) * 100.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Customers", f"{total_customers:,}", "Synthetic telecom portfolio")
    with c2:
        render_kpi_card("Churned Customers", f"{churned_count:,}", "Status: Churn = Yes")
    with c3:
        render_kpi_card("Retained Customers", f"{retained_count:,}", f"{retention_rate:.2f}% retained")
    with c4:
        render_kpi_card("Overall Churn Rate", f"{churn_rate:.2f}%", "Target class prevalence")

    col_chart_l, col_chart_r = st.columns([1.15, 1.0])

    with col_chart_l:
        counts_df = (
            df["Churn"]
            .value_counts()
            .rename_axis("Churn")
            .reset_index(name="Customers")
        )
        counts_df["Share"] = (counts_df["Customers"] / total_customers * 100).round(2)
        fig_bar = px.bar(
            counts_df,
            x="Churn",
            y="Customers",
            color="Churn",
            text=counts_df.apply(
                lambda r: f"{int(r['Customers']):,} ({r['Share']:.2f}%)", axis=1
            ),
            color_discrete_map={
                "No": PALETTE["wine"],
                "Yes": PALETTE["champagne_gold"],
            },
        )
        fig_bar.update_traces(textposition="outside", marker_line_color=PALETTE["deep_burgundy"], marker_line_width=1.2)
        fig_bar.update_yaxes(range=[0, max(counts_df["Customers"]) * 1.18])
        _plotly_luxe_layout(fig_bar, "Customer Churn Distribution (Count & Share)")
        fig_bar.update_layout(showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_chart_r:
        fig_pie = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained (No)", "Churned (Yes)"],
                    values=[retained_count, churned_count],
                    hole=0.56,
                    marker=dict(
                        colors=[PALETTE["wine"], PALETTE["champagne_gold"]],
                        line=dict(color=PALETTE["warm_ivory"], width=2.5),
                    ),
                    textinfo="percent",
                    texttemplate="%{percent:.2%}",
                    textposition="inside",
                    textfont=dict(color=PALETTE["warm_ivory"], size=13),
                )
            ]
        )
        _plotly_luxe_layout(fig_pie, "Retention vs. Churn Split")
        fig_pie.update_layout(margin=dict(l=24, r=24, t=58, b=36))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Key Business Insights")
    contract_rates = (df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)).to_dict()
    internet_rates = (df.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean() * 100)).to_dict()
    avg_tenure_churn = df.loc[df["Churn"] == "Yes", "tenure"].mean()
    avg_tenure_stay = df.loc[df["Churn"] == "No", "tenure"].mean()
    avg_charge_churn = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()
    avg_charge_stay = df.loc[df["Churn"] == "No", "MonthlyCharges"].mean()

    i1, i2 = st.columns(2)
    with i1:
        st.markdown(
            f"""
            <div class="luxe-card">
                <h4>Contract Commitment Drives Retention</h4>
                <p>Month-to-month subscribers churn at <strong>{contract_rates.get('Month-to-month', 0):.1f}%</strong>,
                compared with <strong>{contract_rates.get('One year', 0):.1f}%</strong> on one-year plans and only
                <strong>{contract_rates.get('Two year', 0):.1f}%</strong> on two-year contracts.</p>
            </div>
            <div class="luxe-card">
                <h4>Tenure & Early-Lifecycle Risk</h4>
                <p>Churned accounts average <strong>{avg_tenure_churn:.1f} months</strong> of tenure versus
                <strong>{avg_tenure_stay:.1f} months</strong> for retained customers—making the first 12 months
                critical for onboarding interventions.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            f"""
            <div class="luxe-card">
                <h4>Fiber Optic Experience & Support Gaps</h4>
                <p>Fiber optic subscribers show a <strong>{internet_rates.get('Fiber optic', 0):.1f}%</strong> churn rate
                versus <strong>{internet_rates.get('DSL', 0):.1f}%</strong> for DSL and
                <strong>{internet_rates.get('No', 0):.1f}%</strong> for phone-only accounts.</p>
            </div>
            <div class="luxe-card">
                <h4>Monthly Spend Sensitivity</h4>
                <p>Churned customers carry higher average monthly bills
                (<strong>${avg_charge_churn:.2f}</strong> vs. <strong>${avg_charge_stay:.2f}</strong>), highlighting
                the value of targeted contract-discount and add-on bundling offers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_prediction_page(best_model: Any) -> None:
    """Section B: Interactive 19-feature customer churn prediction interface."""
    render_hero(
        "ChurnSense AI • Live Inference",
        "Customer Churn Prediction",
        "Enter all 19 customer profile, service, and billing features to predict churn likelihood, "
        "probability score, risk classification, and tailored retention actions via models/best_model.pkl.",
    )

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### Customer Profile")
            gender = st.selectbox("Gender", sorted(CATEGORICAL_ALLOWED_VALUES["gender"]))
            senior_choice = st.selectbox("Senior Citizen", ["No (0)", "Yes (1)"])
            senior_citizen = 1 if senior_choice == "Yes (1)" else 0
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=120, value=6, step=1)

            st.markdown("#### Billing & Contract")
            contract = st.selectbox(
                "Contract Type", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        with col2:
            st.markdown("#### Core Connectivity")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )
            internet_service = st.selectbox(
                "Internet Service", ["Fiber optic", "DSL", "No"]
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)", min_value=1.0, max_value=500.0, value=89.50, step=0.50
            )
            total_charges = st.number_input(
                "Total Charges ($)", min_value=0.0, max_value=50000.0, value=540.00, step=10.0
            )

        with col3:
            st.markdown("#### Value-Added Services")
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["Yes", "No", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["Yes", "No", "No internet service"]
            )

        submitted = st.form_submit_button("Predict Customer Churn", use_container_width=True)

    if submitted:
        customer_payload: dict[str, Any] = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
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
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }

        try:
            result = predict_churn(customer_payload, model=best_model)
        except ValueError as err:
            st.error(f"Input Validation Error: {err}")
            return
        except Exception as err:
            st.error(f"Prediction Failed: {err}")
            return

        is_churn = result["prediction_label"] == "Likely to Churn"
        banner_bg = PALETTE["deep_burgundy"] if is_churn else PALETTE["wine"]
        prob_pct = result["churn_probability_pct"]
        risk = result["risk_level"]

        st.markdown(
            f"""
            <div class="prediction-banner" style="background-color: {banner_bg}; color: {PALETTE['warm_ivory']};">
                <div style="color:{PALETTE['champagne_gold']}; font-size:0.78rem; font-weight:700; letter-spacing:0.12em; text-transform:uppercase;">
                    Prediction Outcome • Logistic Regression Best Model
                </div>
                <h2 style="color:{PALETTE['warm_ivory']}; margin:0.25rem 0 0.35rem 0;">
                    {result['prediction_label']} &nbsp;|&nbsp; {prob_pct:.2f}% Churn Probability &nbsp;|&nbsp; {risk}
                </h2>
                <p style="color:{PALETTE['soft_beige']}; margin:0;">
                    <strong>Recommended Retention Action:</strong> {result['recommendation']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2, r3 = st.columns(3)
        with r1:
            render_kpi_card("Prediction", result["prediction_label"], "Threshold: 50.0% probability")
        with r2:
            render_kpi_card("Churn Probability", f"{prob_pct:.2f}%", f"Stay probability: {100.0 - prob_pct:.2f}%")
        with r3:
            render_kpi_card("Risk Category", risk, "Low <35% | Med 35–65% | High ≥65%")

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_pct,
                number={"suffix": "%", "font": {"color": PALETTE["deep_burgundy"], "size": 36}},
                title={"text": "Customer Churn Risk Meter", "font": {"color": PALETTE["deep_burgundy"], "size": 16}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": PALETTE["deep_burgundy"]},
                    "bar": {"color": PALETTE["deep_burgundy"]},
                    "bgcolor": PALETTE["soft_beige"],
                    "borderwidth": 1.5,
                    "bordercolor": PALETTE["champagne_gold"],
                    "steps": [
                        {"range": [0, 35], "color": PALETTE["soft_beige"]},
                        {"range": [35, 65], "color": PALETTE["dusty_rose"]},
                        {"range": [65, 100], "color": PALETTE["wine"]},
                    ],
                    "threshold": {
                        "line": {"color": PALETTE["champagne_gold"], "width": 4},
                        "thickness": 0.85,
                        "value": 50,
                    },
                },
            )
        )
        _plotly_luxe_layout(fig_gauge, "Probability Calibration Gauge", height=320)
        st.plotly_chart(fig_gauge, use_container_width=True)


def render_analytics_page(df: pd.DataFrame) -> None:
    """Section C: Interactive Customer Analytics with live filtering."""
    render_hero(
        "ChurnSense AI • Customer Analytics",
        "Interactive Behavioral & Segment Analytics",
        "Explore churn drivers across contract commitments, internet technologies, tenure cohorts, "
        "and monthly spending using live filters.",
    )

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        selected_contracts = st.multiselect(
            "Contract Type",
            options=sorted(df["Contract"].unique()),
            default=sorted(df["Contract"].unique()),
        )
    with f2:
        selected_internet = st.multiselect(
            "Internet Service",
            options=sorted(df["InternetService"].unique()),
            default=sorted(df["InternetService"].unique()),
        )
    with f3:
        selected_payment = st.multiselect(
            "Payment Method",
            options=sorted(df["PaymentMethod"].unique()),
            default=sorted(df["PaymentMethod"].unique()),
        )
    with f4:
        tenure_range = st.slider(
            "Tenure Range (Months)",
            min_value=int(df["tenure"].min()),
            max_value=int(df["tenure"].max()),
            value=(int(df["tenure"].min()), int(df["tenure"].max())),
        )

    filtered = df[
        df["Contract"].isin(selected_contracts)
        & df["InternetService"].isin(selected_internet)
        & df["PaymentMethod"].isin(selected_payment)
        & df["tenure"].between(tenure_range[0], tenure_range[1])
    ]

    if filtered.empty:
        st.warning("No customer records match the selected filter criteria. Adjust filters above.")
        return

    filt_churn = (filtered["Churn"] == "Yes").mean() * 100.0
    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card("Filtered Customers", f"{len(filtered):,}", f"of {len(df):,} total records")
    with m2:
        render_kpi_card("Segment Churn Rate", f"{filt_churn:.2f}%", f"{int((filtered['Churn']=='Yes').sum()):,} churned")
    with m3:
        render_kpi_card("Avg. Monthly Charge", f"${filtered['MonthlyCharges'].mean():.2f}", f"Avg. tenure: {filtered['tenure'].mean():.1f} mos")

    churn_colors = {"No": PALETTE["wine"], "Yes": PALETTE["champagne_gold"]}

    c_top_l, c_top_r = st.columns(2)
    with c_top_l:
        contract_grp = (
            filtered.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        )
        fig_contract = px.bar(
            contract_grp,
            x="Contract",
            y="Customers",
            color="Churn",
            barmode="group",
            color_discrete_map=churn_colors,
            category_orders={"Contract": ["Month-to-month", "One year", "Two year"], "Churn": ["No", "Yes"]},
        )
        _plotly_luxe_layout(fig_contract, "Churn by Contract Type")
        st.plotly_chart(fig_contract, use_container_width=True)

    with c_top_r:
        internet_grp = (
            filtered.groupby(["InternetService", "Churn"]).size().reset_index(name="Customers")
        )
        fig_internet = px.bar(
            internet_grp,
            x="InternetService",
            y="Customers",
            color="Churn",
            barmode="group",
            color_discrete_map=churn_colors,
            category_orders={"InternetService": ["DSL", "Fiber optic", "No"], "Churn": ["No", "Yes"]},
        )
        _plotly_luxe_layout(fig_internet, "Churn by Internet Service")
        st.plotly_chart(fig_internet, use_container_width=True)

    c_bot_l, c_bot_r = st.columns(2)
    with c_bot_l:
        fig_tenure = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            nbins=24,
            barmode="overlay",
            opacity=0.82,
            color_discrete_map=churn_colors,
            category_orders={"Churn": ["No", "Yes"]},
        )
        _plotly_luxe_layout(fig_tenure, "Customer Tenure Distribution (Months)")
        st.plotly_chart(fig_tenure, use_container_width=True)

    with c_bot_r:
        fig_charges = px.histogram(
            filtered,
            x="MonthlyCharges",
            color="Churn",
            nbins=24,
            barmode="overlay",
            opacity=0.82,
            color_discrete_map={"No": PALETTE["deep_burgundy"], "Yes": PALETTE["dusty_rose"]},
            category_orders={"Churn": ["No", "Yes"]},
        )
        _plotly_luxe_layout(fig_charges, "Monthly Charges Distribution ($)")
        st.plotly_chart(fig_charges, use_container_width=True)


def render_model_performance_page() -> None:
    """Section D: Model evaluation metrics, comparison, curves, matrices, and CV."""
    render_hero(
        "ChurnSense AI • Model Performance",
        "Evaluation & Model Comparison",
        "Holdout test set comparison (n=400) and 5-fold stratified cross-validation results (n=1,600) "
        "for Logistic Regression vs. Random Forest Classifier.",
    )

    comp_df = get_comparison_table()
    details = get_holdout_evaluation_details()
    lr_m = details["Logistic Regression"]["metrics"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy", f"{lr_m['Accuracy']:.4f}", "Best: Logistic Reg.")
    with k2:
        render_kpi_card("Precision", f"{lr_m['Precision']:.4f}", "Best: Logistic Reg.")
    with k3:
        render_kpi_card("Recall", f"{lr_m['Recall']:.4f}", "Best: Logistic Reg.")
    with k4:
        render_kpi_card("F1-score", f"{lr_m['F1-score']:.4f}", "Best: Logistic Reg.")
    with k5:
        render_kpi_card("ROC-AUC", f"{lr_m['ROC-AUC']:.4f}", "Best: Logistic Reg.")

    col_tbl, col_bar = st.columns([0.95, 1.35])
    with col_tbl:
        st.markdown("#### Holdout Comparison Table")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        st.markdown(
            f"""
            <div class="luxe-card">
                <h4>Selected Best Model: Logistic Regression</h4>
                <p>Logistic Regression leads across all five holdout evaluation metrics—capturing
                <strong>81.54%</strong> of churners (106 TP / 24 FN vs. 103 TP / 27 FN for Random Forest)
                with superior ROC-AUC (<strong>0.9106</strong>).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_bar:
        comp_melted = comp_df.melt(
            id_vars="Metric", var_name="Model", value_name="Score"
        )
        fig_comp = px.bar(
            comp_melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text=comp_melted["Score"].map(lambda v: f"{v:.3f}"),
            color_discrete_map={
                "Logistic Regression": PALETTE["wine"],
                "Random Forest": PALETTE["champagne_gold"],
            },
        )
        fig_comp.update_traces(textposition="outside")
        fig_comp.update_yaxes(range=[0, 1.08])
        _plotly_luxe_layout(fig_comp, "Logistic Regression vs. Random Forest (Holdout)")
        st.plotly_chart(fig_comp, use_container_width=True)

    c_roc, c_pr = st.columns(2)
    with c_roc:
        lr_d = details["Logistic Regression"]
        rf_d = details["Random Forest"]
        fig_roc = go.Figure()
        fig_roc.add_trace(
            go.Scatter(
                x=lr_d["fpr"],
                y=lr_d["tpr"],
                mode="lines",
                name=f"Logistic Regression (AUC={lr_d['metrics']['ROC-AUC']:.4f})",
                line=dict(color=PALETTE["deep_burgundy"], width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=rf_d["fpr"],
                y=rf_d["tpr"],
                mode="lines",
                name=f"Random Forest (AUC={rf_d['metrics']['ROC-AUC']:.4f})",
                line=dict(color=PALETTE["champagne_gold"], width=3),
            )
        )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline (0.50)",
                line=dict(color=PALETTE["dusty_rose"], width=2, dash="dash"),
            )
        )
        _plotly_luxe_layout(fig_roc, "ROC Curve Comparison")
        fig_roc.update_xaxes(title="False Positive Rate")
        fig_roc.update_yaxes(title="True Positive Rate (Recall)")
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_pr:
        baseline = float(details["y_test"].mean())
        fig_pr = go.Figure()
        fig_pr.add_trace(
            go.Scatter(
                x=lr_d["pr_rec"],
                y=lr_d["pr_prec"],
                mode="lines",
                name=f"Logistic Regression (AP={lr_d['ap']:.4f})",
                line=dict(color=PALETTE["deep_burgundy"], width=3),
            )
        )
        fig_pr.add_trace(
            go.Scatter(
                x=rf_d["pr_rec"],
                y=rf_d["pr_prec"],
                mode="lines",
                name=f"Random Forest (AP={rf_d['ap']:.4f})",
                line=dict(color=PALETTE["champagne_gold"], width=3),
            )
        )
        fig_pr.add_hline(
            y=baseline,
            line_dash="dash",
            line_color=PALETTE["dusty_rose"],
            annotation_text=f"Baseline ({baseline:.2f})",
        )
        _plotly_luxe_layout(fig_pr, "Precision-Recall Curve Comparison")
        fig_pr.update_xaxes(title="Recall")
        fig_pr.update_yaxes(title="Precision", range=[0, 1.05])
        st.plotly_chart(fig_pr, use_container_width=True)

    st.subheader("Confusion Matrices & Cross-Validation Comparison")
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        lr_cm_path = CHARTS_DIR / "09_confusion_matrix_logistic_regression.png"
        if lr_cm_path.is_file():
            st.image(str(lr_cm_path), caption="Logistic Regression Confusion Matrix", use_container_width=True)
    with m_col2:
        rf_cm_path = CHARTS_DIR / "10_confusion_matrix_random_forest.png"
        if rf_cm_path.is_file():
            st.image(str(rf_cm_path), caption="Random Forest Confusion Matrix", use_container_width=True)
    with m_col3:
        cv_path = CHARTS_DIR / "14_cv_score_comparison.png"
        if cv_path.is_file():
            st.image(str(cv_path), caption="5-Fold Cross-Validation Comparison", use_container_width=True)


def render_project_info_page() -> None:
    """Section E: Project objective, dataset info, stack, methodology, and disclaimer."""
    render_hero(
        "ChurnSense AI • Documentation",
        "Project Information & Methodology",
        "Architecture, dataset specification, technology stack, and synthetic data governance "
        "for the Skillinf Internship Final Project.",
    )

    p1, p2 = st.columns(2)
    with p1:
        st.markdown(
            """
            <div class="luxe-card">
                <h4>Project Objective</h4>
                <p>Predict telecom customer churn likelihood, provide calibrated churn probability scores,
                categorize accounts into actionable risk tiers (Low, Medium, High Risk), and deliver
                executive retention analytics through a luxury interactive dashboard.</p>
            </div>
            <div class="luxe-card">
                <h4>Dataset Information</h4>
                <p><strong>File:</strong> <code>data/customer_churn.csv</code><br>
                <strong>Dimensions:</strong> 2,000 customer records × 21 columns (19 model features,
                <code>customerID</code> identifier excluded, binary target <code>Churn</code>).<br>
                <strong>Quality:</strong> 0 missing cells, 0 duplicates, 67.45% retained / 32.55% churned.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        st.markdown(
            """
            <div class="luxe-card">
                <h4>Technology Stack</h4>
                <p><strong>Core:</strong> Python 3.13.5, Pandas, NumPy, Joblib<br>
                <strong>Machine Learning:</strong> Scikit-learn (ColumnTransformer, Pipeline,
                LogisticRegression, RandomForestClassifier)<br>
                <strong>Visualization & UI:</strong> Streamlit, Plotly, Matplotlib, Seaborn<br>
                <strong>Testing:</strong> Pytest</p>
            </div>
            <div class="luxe-card">
                <h4>Model Development Methodology</h4>
                <p>Stratified 80:20 split (1,600 train / 400 holdout, <code>random_state=42</code>)
                performed prior to preprocessing. Missing-value imputation, StandardScaler, and
                OneHotEncoder are wrapped inside Scikit-learn Pipelines and fitted strictly inside each
                5-fold CV training fold and on <code>X_train</code> only—eliminating data leakage.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="luxe-card" style="border-left: 5px solid #C6A15B;">
            <h4>Synthetic Dataset Disclaimer</h4>
            <p>All customer records in <code>data/customer_churn.csv</code> were synthetically generated
            using Python, Pandas, and NumPy with a fixed random seed (<code>42</code>) for academic and
            machine learning prototyping purposes. No real customer personally identifiable information (PII)
            is contained in this project, and model metrics reflect generalization on this simulated
            distribution.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Main Streamlit dashboard controller."""
    inject_royal_luxe_css()

    with st.sidebar:
        if FULL_LOGO_PATH.is_file():
            full_b64 = _load_image_base64(str(FULL_LOGO_PATH))
            st.markdown(
                f"""
                <div class="sidebar-logo-card">
                    <img src="data:image/png;base64,{full_b64}" alt="ChurnSense AI Full Logo" />
                </div>
                """,
                unsafe_allow_html=True,
            )

        page = st.radio(
            "Navigation",
            [
                "Overview",
                "Customer Churn Prediction",
                "Customer Analytics",
                "Model Performance",
                "Project Information",
            ],
        )

        st.markdown(
            f"""
            <div style="margin-top: 1.5rem; padding: 0.85rem; border-radius: 10px;
                        background-color: rgba(87, 38, 61, 0.55); border: 1px solid rgba(198, 161, 91, 0.4);">
                <div style="font-size:0.75rem; color:{PALETTE['champagne_gold']}; font-weight:700; text-transform:uppercase;">
                    Active Production Model
                </div>
                <div style="font-size:0.92rem; color:{PALETTE['warm_ivory']}; margin-top:0.25rem;">
                    Logistic Regression<br>
                    <span style="font-size:0.8rem; color:{PALETTE['soft_beige']};">ROC-AUC: 0.9106 | Recall: 81.54%</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        df = get_dataset()
        best_model = get_best_model()
    except Exception as exc:
        st.error(f"Startup Error loading dataset or trained model: {exc}")
        st.stop()

    if page == "Overview":
        render_overview_page(df)
    elif page == "Customer Churn Prediction":
        render_prediction_page(best_model)
    elif page == "Customer Analytics":
        render_analytics_page(df)
    elif page == "Model Performance":
        render_model_performance_page()
    elif page == "Project Information":
        render_project_info_page()


if __name__ == "__main__":
    main()
