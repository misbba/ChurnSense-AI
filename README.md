<div align="center">

<img src="assets/churnsense_full_logo.png" alt="ChurnSense AI Logo" width="400" />

# ChurnSense AI – Customer Churn Prediction Using Machine Learning

**An end-to-end machine learning application that analyzes customer data, predicts customer churn, identifies important churn patterns, and presents customer analytics through an interactive Streamlit dashboard.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit%20App-57263D?style=for-the-badge&logo=streamlit&logoColor=white)](https://churnsense-ai-k783kdfw2qmgbbwgkfejtv.streamlit.app/)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-351525?style=for-the-badge&logo=github&logoColor=white)](https://github.com/misbba/ChurnSense-AI)

![Python](https://img.shields.io/badge/Python-3.13-351525?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.9.1-57263D?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-C6A15B?style=flat-square&logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-34%20Passed-A65D78?style=flat-square&logo=pytest&logoColor=white)

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Technologies and Tools](#technologies-and-tools)
- [Dataset Description](#dataset-description)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Data Preprocessing](#data-preprocessing)
- [Machine Learning Algorithm](#machine-learning-algorithm)
- [Model Training and Evaluation](#model-training-and-evaluation)
- [Model Performance](#model-performance)
- [Project Screenshots](#project-screenshots)
- [Dashboard Pages Explanation](#dashboard-pages-explanation)
- [Data Visualizations](#data-visualizations)
- [Project Folder Structure](#project-folder-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Live Demo](#live-demo)
- [GitHub Repository](#github-repository)
- [Testing and Validation](#testing-and-validation)
- [Future Enhancements](#future-enhancements)
- [Learning Outcomes](#learning-outcomes)
- [Conclusion](#conclusion)
- [Author](#author)

---

## Project Overview

**ChurnSense AI – Customer Churn Prediction Using Machine Learning** is an intermediate-level **Skillinf Internship Final Project** that implements a complete, reproducible supervised machine learning pipeline and interactive analytics dashboard for telecom customer retention. Using `19` customer demographic, account tenure, subscribed service, contract, and billing attributes, the application predicts whether a customer is **Likely to Churn** or **Likely to Stay**, computes calibrated churn probabilities, assigns retention risk tiers (**Low Risk**, **Medium Risk**, **High Risk**), and generates actionable retention recommendations.

The project covers the full machine learning lifecycle: reproducible synthetic telecom dataset generation and validation, exploratory data analysis (EDA) with custom **Royal Luxe Analytics** visualizations, leakage-free preprocessing with Scikit-learn `ColumnTransformer` and `Pipeline`, 5-fold stratified cross-validation comparing **Logistic Regression** and **Random Forest Classifier**, Joblib artifact serialization, automated `pytest` validation (`34` tests), and a five-page **Streamlit** web application deployed on Streamlit Community Cloud.

---

## Problem Statement

Customer attrition is one of the highest-cost operational challenges for subscription-based telecom businesses, where acquiring a new subscriber is substantially more expensive than retaining an existing one. However, churn signals—such as short tenure, month-to-month contracts, electronic check payments, higher monthly charges, and missing support add-ons—are distributed across many customer attributes and are difficult to monitor manually at scale.

Without an automated predictive system, retention teams react only after a customer cancels service. **ChurnSense AI** addresses this by scoring churn probability ahead of cancellation, categorizing accounts into clear risk tiers, and surfacing key behavioral drivers so retention outreach can be prioritized effectively.

---

## Project Objectives

1. Generate and validate a realistic, reproducible `2,000`-record synthetic telecom customer churn dataset (`data/customer_churn.csv`) with `21` columns and zero unintended missing or duplicate values.
2. Perform Exploratory Data Analysis (EDA) and export summary reports and visual insights into `results/` and `results/charts/`.
3. Prevent data leakage by executing an `80:20` stratified train-test split (`random_state=42`) prior to fitting any imputation, scaling, or encoding transformer.
4. Train, cross-validate, and compare **Logistic Regression** and **Random Forest Classifier** using Scikit-learn `Pipeline`s (`class_weight="balanced"`).
5. Evaluate both models on the untouched `400`-sample holdout test set using **Accuracy**, **Precision**, **Recall**, **F1-score**, **ROC-AUC**, confusion matrices, ROC curves, and Precision-Recall curves.
6. Serialize the top-performing model (`models/best_model.pkl`) and build a validated inference service (`src/predict.py`).
7. Deliver a responsive five-page interactive **Streamlit** dashboard (`app.py`) styled consistently in the **Royal Luxe Analytics** color palette (`#351525`, `#57263D`, `#A65D78`, `#C6A15B`, `#F5EFE7`, `#E6D8CE`).
8. Verify dataset integrity, leakage-free preprocessing, model training, input validation, and risk scoring with automated `pytest` tests.

---

## Key Features

- **Executive Overview Dashboard:** Displays portfolio KPIs (`2,000` Total Customers, `651` Churned Customers, `1,349` Retained Customers, `32.55%` Overall Churn Rate), interactive Plotly distribution charts, and dynamic business insight cards.
- **Real-Time Customer Churn Prediction:** Interactive 19-feature form with strict schema and service-dependency validation (`src/predict.py`), outputting `Likely to Churn` / `Likely to Stay`, percentage probability, a Plotly risk gauge, risk tier classification, and tailored retention recommendations.
- **Interactive Customer Analytics:** Multi-filter segmentation by Contract Type, Internet Service, Payment Method, and Tenure Range (`1–72` months) with live-updating KPIs and four Plotly visualizations.
- **Model Performance & Comparison:** Side-by-side holdout and 5-fold cross-validation metrics comparing Logistic Regression and Random Forest, interactive ROC and Precision-Recall curves, confusion matrices, and selection rationale.
- **Royal Luxe Analytics Design System:** Cohesive luxury visual identity with custom CSS, branded sidebar card (`assets/churnsense_full_logo.png`), hero header icon (`assets/churnsense_icon.png`), and symbol-only browser favicon (`assets/favicon.png`).
- **Automated Quality Assurance:** Comprehensive `pytest` test suite (`34` passing tests) spanning dataset validation, preprocessing leakage checks, model training, and prediction edge cases.

---

## Technologies and Tools

| Category | Technologies Used |
| :--- | :--- |
| **Programming Language** | Python 3 (`3.13.5`) |
| **Data Processing** | Pandas (`3.0.5`), NumPy (`2.5.3`) |
| **Machine Learning** | Scikit-learn (`1.9.1`: `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `StratifiedKFold`, `LogisticRegression`, `RandomForestClassifier`, evaluation metrics) |
| **Model Persistence** | Joblib (`1.6.0`) |
| **Interactive Dashboard** | Streamlit (`1.67.0`) |
| **Data Visualization** | Plotly (`7.2.0`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`) |
| **Testing & Validation** | Pytest (`9.1.1`) |
| **Interactive Exploration** | Jupyter Notebook (`1.1.1` / `7.7.0`) |
| **IDE & Version Control** | IntelliJ IDEA (`.idea/` Run Configuration), Git, and GitHub |

---

## Dataset Description

The dataset is stored at [`data/customer_churn.csv`](data/customer_churn.csv) and generated reproducibly by [`src/generate_data.py`](src/generate_data.py) using `random_state=42`.

> **Synthetic Data Disclaimer:** All `2,000` customer records in `data/customer_churn.csv` are **synthetically generated** using Python, Pandas, and NumPy (`random_state=42`) to model realistic telecom churn patterns for academic and machine learning prototyping purposes. No real customer personally identifiable information (PII) is used, and model evaluation metrics reflect generalization on this simulated distribution.

- **Total Records:** `2,000` customers
- **Total Columns:** `21` (`1` unique identifier `customerID`, `19` predictive input features, `1` binary target `Churn`)
- **Missing Values:** `0` across all `21` columns
- **Duplicate Records:** `0`
- **Target Distribution (`Churn`):**
  - `No` (Retained): `1,349` (`67.45%`)
  - `Yes` (Churned): `651` (`32.55%`)

### Numerical Features Summary

| Feature | Type | Description | Min | Mean | Std | Max |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `SeniorCitizen` | `int64` | Senior citizen indicator (`0` = No, `1` = Yes) | `0` | `0.16` | `0.36` | `1` |
| `tenure` | `int64` | Months subscribed with the telecom provider | `1` | `30.53` | `21.49` | `72` |
| `MonthlyCharges` | `float64` | Monthly billing amount (`$`) | `18.25` | `65.84` | `28.82` | `118.75` |
| `TotalCharges` | `float64` | Cumulative billed amount over tenure (`$`) | `18.25` | `2,063.11` | `1,884.48` | `8,954.27` |

### Categorical & Identifier Features

| Column | Role | Allowed / Observed Values |
| :--- | :--- | :--- |
| `customerID` | Identifier (Excluded from ML) | Unique IDs `CUST-0001` to `CUST-2000` |
| `gender` | Demographic | `Male` (`50.9%`), `Female` (`49.1%`) |
| `Partner` | Demographic | `Yes` (`50.1%`), `No` (`49.9%`) |
| `Dependents` | Demographic | `No` (`71.6%`), `Yes` (`28.4%`) |
| `PhoneService` | Core Service | `Yes` (`89.5%`), `No` (`10.5%`) |
| `MultipleLines` | Phone Add-on | `No` (`51.0%`), `Yes` (`38.4%`), `No phone service` (`10.5%`) |
| `InternetService` | Core Service | `Fiber optic` (`42.2%`), `DSL` (`37.0%`), `No` (`20.8%`) |
| `OnlineSecurity` | Internet Add-on | `No`, `Yes`, `No internet service` |
| `OnlineBackup` | Internet Add-on | `No`, `Yes`, `No internet service` |
| `DeviceProtection` | Internet Add-on | `No`, `Yes`, `No internet service` |
| `TechSupport` | Internet Add-on | `No`, `Yes`, `No internet service` |
| `StreamingTV` | Internet Add-on | `No`, `Yes`, `No internet service` |
| `StreamingMovies` | Internet Add-on | `No`, `Yes`, `No internet service` |
| `Contract` | Account Term | `Month-to-month` (`47.1%`), `One year` (`26.7%`), `Two year` (`26.2%`) |
| `PaperlessBilling` | Billing Preference | `Yes` (`60.1%`), `No` (`40.0%`) |
| `PaymentMethod` | Payment Channel | `Electronic check`, `Bank transfer (automatic)`, `Credit card (automatic)`, `Mailed check` |
| `Churn` | **Target Variable** | `No` (`67.45%`), `Yes` (`32.55%`) |

---

## Machine Learning Workflow

1. **Synthetic Data Generation & Validation (`src/generate_data.py`):** Generate `2,000` telecom records with realistic churn propensities, export `data/customer_churn.csv`, write `results/dataset_report.txt`, and render `8` EDA charts.
2. **Feature Separation & Stratified Splitting (`src/preprocess.py`):** Drop `customerID`, encode `Churn` (`No=0`, `Yes=1`), and apply an `80:20` stratified split (`1,600` training / `400` holdout test, `random_state=42`).
3. **Leak-Free Preprocessing (`ColumnTransformer`):** Construct independent numeric and categorical transformation pipelines and fit strictly on training data.
4. **Pipeline Cross-Validation (`src/train_model.py`):** Wrap `preprocessor` and candidate classifiers inside Scikit-learn `Pipeline`s and evaluate using 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the `1,600` training samples.
5. **Holdout Evaluation & Selection:** Fit each candidate pipeline on the full `1,600`-row training split and compare on the untouched `400`-row holdout test set.
6. **Artifact Persistence (`models/`):** Export `preprocessor.pkl`, `logistic_regression.pkl`, `random_forest.pkl`, and `best_model.pkl` via Joblib alongside evaluation reports and charts in `results/`.
7. **Validated Inference & UI (`src/predict.py`, `app.py`):** Load `models/best_model.pkl`, validate all `19` customer features, and serve predictions, risk tiers, and interactive analytics in Streamlit.

---

## Data Preprocessing

Implemented in [`src/preprocess.py`](src/preprocess.py) and documented in [`results/preprocessing_report.txt`](results/preprocessing_report.txt) and [`results/train_test_summary.txt`](results/train_test_summary.txt):

- **Excluded Column:** `customerID` is removed to prevent identifier memorization; `Churn` is separated into binary target `y` (`0`/`1`).
- **Numerical Pipeline (`4` features):** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical Pipeline (`15` features):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- **Transformed Feature Space:** `45` model features (`4` standardized numerical features + `41` one-hot encoded categorical indicators).
- **Stratified Split Preservation:**
  - **Full Dataset (`n=2,000`):** `No = 1,349 (67.45%)` | `Yes = 651 (32.55%)`
  - **Training Set (`n=1,600`):** `No = 1,079 (67.44%)` | `Yes = 521 (32.56%)`
  - **Holdout Test Set (`n=400`):** `No = 270 (67.50%)` | `Yes = 130 (32.50%)`
- **Data Leakage Prevention:** Splitting occurs **before** any statistical parameter (medians, modes, scaling means/variances, or one-hot categories) is computed. Both `src/preprocess.py` (`fit_transform(X_train)`) and `src/train_model.py` (`Pipeline` inside each CV fold) guarantee test data is never seen during fitting.

---

## Machine Learning Algorithm

Two classification algorithms were wrapped in Scikit-learn `Pipeline`s and trained with `class_weight="balanced"` and `random_state=42` to handle class imbalance (`32.55%` positive churn class):

1. **Logistic Regression (Selected Best Model → `models/best_model.pkl`)**
   - **Configuration:** `LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight="balanced", random_state=42)`
   - **Role:** Models linear log-odds relationships across the `45` preprocessed features, delivering strong churn recall, well-calibrated churn probabilities (`predict_proba`), and interpretable risk separation.
2. **Random Forest Classifier (`models/random_forest.pkl`)**
   - **Configuration:** `RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_split=10, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=-1)`
   - **Role:** Ensemble decision-tree benchmark evaluated to test whether non-linear interactions improve churn detection over Logistic Regression.

---

## Model Training and Evaluation

Both pipelines were evaluated inside [`src/train_model.py`](src/train_model.py) using:
- **5-Fold Stratified Cross-Validation** on the `1,600` training records (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), fitting preprocessing separately within every fold.
- **Holdout Test Set Evaluation** on the untouched `400` test records across five metrics (**Accuracy**, **Precision**, **Recall**, **F1-score**, **ROC-AUC**), plus confusion matrices, classification reports, ROC curves, and Precision-Recall curves.

### 5-Fold Cross-Validation Summary (Training Set, `n = 1,600`)

| Metric | Logistic Regression (Mean ± SD) | Random Forest (Mean ± SD) |
| :--- | :---: | :---: |
| **Accuracy** | `0.7819 ± 0.0184` | `0.7838 ± 0.0168` |
| **Precision** | `0.6320 ± 0.0275` | `0.6421 ± 0.0265` |
| **Recall** | **`0.7946 ± 0.0161`** | `0.7620 ± 0.0207` |
| **F1-score** | **`0.7038 ± 0.0207`** | `0.6967 ± 0.0206` |
| **ROC-AUC** | **`0.8647 ± 0.0065`** | `0.8614 ± 0.0079` |

---

## Model Performance

### Holdout Test Set Comparison (`n = 400`)

Data sourced directly from [`results/model_comparison.csv`](results/model_comparison.csv) and [`results/model_evaluation_report.txt`](results/model_evaluation_report.txt):

| Metric | Logistic Regression (Selected) | Random Forest |
| :--- | :---: | :---: |
| **Accuracy** | **`0.8300`** | `0.8250` |
| **Precision** | **`0.7067`** | `0.7055` |
| **Recall** | **`0.8154`** | `0.7923` |
| **F1-score** | **`0.7571`** | `0.7464` |
| **ROC-AUC** | **`0.9106`** | `0.9018` |

### Holdout Confusion Matrices (`n = 400`: `270` No Churn, `130` Churn)

| Model | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression (Selected)** | `226` | `44` | **`24`** | **`106`** |
| **Random Forest** | `227` | `43` | `27` | `103` |

### Why Logistic Regression Was Selected

- Logistic Regression outperformed Random Forest on **all five holdout metrics**, achieving a higher churn-priority composite score (`0.8195` vs. `0.8052`, weighted `0.35` Recall + `0.35` F1-score + `0.25` ROC-AUC + `0.05` Accuracy).
- In customer churn prediction, **False Negatives** (failing to detect an at-risk customer who subsequently cancels) are significantly costlier than proactive retention outreach. Logistic Regression detected `106` of `130` churners (`81.54%` Recall, missing `24`) versus `103` of `130` (`79.23%` Recall, missing `27`) for Random Forest, while also achieving superior probability ranking (`0.9106` ROC-AUC).

---

## Project Screenshots

### 1. Overview
![ChurnSense AI Overview](screenshots/01_overview.png)
*Executive Overview displaying the sidebar full-logo card (`assets/churnsense_full_logo.png`), left-symbol hero banner (`assets/churnsense_icon.png`), four KPI cards (`2,000` Total Customers, `651` Churned, `1,349` Retained, `32.55%` Churn Rate), Plotly distribution & split charts, and key business insights.*

### 2. Customer Churn Prediction
![ChurnSense AI Customer Churn Prediction](screenshots/02_customer_churn_prediction.png)
*Interactive 19-feature prediction form with live inference from `models/best_model.pkl`, showing a `Likely to Churn` result (`95.06%` probability, `High Risk`), tailored retention recommendations, and the Plotly probability calibration gauge.*

### 3. Customer Analytics
![ChurnSense AI Customer Analytics](screenshots/03_customer_analytics.png)
*Segment analytics page with interactive Contract Type, Internet Service, Payment Method, and Tenure filters alongside four Plotly charts exploring contract, internet, tenure, and monthly charge churn patterns.*

### 4. Model Performance
![ChurnSense AI Model Performance](screenshots/04_model_performance.png)
*Evaluation dashboard displaying the five holdout KPI cards, Logistic Regression vs. Random Forest comparison table and bar chart, interactive ROC and Precision-Recall curves, confusion matrices, and 5-fold cross-validation chart.*

### 5. Project Information
![ChurnSense AI Project Information](screenshots/05_project_information.png)
*Documentation page summarizing project objectives, dataset specifications, technology stack, leakage-free methodology, and the synthetic dataset disclaimer.*

---

## Dashboard Pages Explanation

Implemented in [`app.py`](app.py) with sidebar radio navigation and `@st.cache_data` / `@st.cache_resource` caching:

1. **Overview (`render_overview_page`):** Summarizes portfolio health (`2,000` customers, `651` churned, `1,349` retained, `32.55%` churn rate), renders Plotly bar and donut churn-split charts, and dynamically calculates contract, internet service, average tenure, and average monthly spend insight cards.
2. **Customer Churn Prediction (`render_prediction_page`):** Collects all `19` customer features across three structured columns (*Customer Profile / Billing & Contract*, *Core Connectivity*, *Value-Added Services*), validates inputs and service dependencies via `predict_churn(...)`, and displays the prediction label, churn probability percentage, risk category (`Low Risk` `< 35%`, `Medium Risk` `35%–64.9%`, `High Risk` `≥ 65%`), retention action plan, and risk meter gauge.
3. **Customer Analytics (`render_analytics_page`):** Provides multiselect filters (`Contract Type`, `Internet Service`, `Payment Method`) and a `Tenure Range` slider (`1–72` months) that dynamically update filtered customer counts, segment churn rate, average monthly charge, and four Plotly distribution charts.
4. **Model Performance (`render_model_performance_page`):** Loads [`results/model_comparison.csv`](results/model_comparison.csv), evaluates the pre-trained `.pkl` pipelines on the deterministic `400`-sample holdout split (`random_state=42`) without retraining, renders interactive Plotly comparison, ROC, and Precision-Recall charts, and displays confusion matrix and 5-fold CV PNGs from `results/charts/`.
5. **Project Information (`render_project_info_page`):** Presents project objectives, dataset dimensions and quality metrics, technology stack, leakage-free ML methodology, and the synthetic data governance disclaimer.

---

## Data Visualizations

All `14` static visualizations are generated using Matplotlib and Seaborn in the **Royal Luxe Analytics** palette and saved under [`results/charts/`](results/charts):

### Exploratory Data Analysis (`src/generate_data.py`)

| Churn Distribution | Contract Type vs. Churn |
| :---: | :---: |
| ![Churn Distribution](results/charts/01_churn_distribution.png) | ![Churn by Contract](results/charts/06_churn_by_contract.png) |
| *Overall target distribution: `1,349` Retained (`67.45%`) vs. `651` Churned (`32.55%`).* | *Month-to-month contracts show substantially higher churn than 1-year and 2-year plans.* |

| Churn by Internet Service | Numerical Correlation Heatmap |
| :---: | :---: |
| ![Churn by Internet Service](results/charts/07_churn_by_internet_service.png) | ![Correlation Heatmap](results/charts/08_correlation_heatmap.png) |
| *Fiber optic subscribers account for the highest share of internet-related churn.* | *Correlations among `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`, and churn.* |

Additional EDA charts saved in `results/charts/`: `02_gender_distribution.png`, `03_tenure_distribution.png`, `04_monthly_charges_distribution.png`, and `05_contract_distribution.png`.

### Model Evaluation & Comparison (`src/train_model.py`)

| ROC Curve Comparison | Precision-Recall Curve Comparison |
| :---: | :---: |
| ![ROC Curve Comparison](results/charts/11_roc_curve_comparison.png) | ![Precision-Recall Comparison](results/charts/12_precision_recall_comparison.png) |
| *Holdout ROC curves: Logistic Regression (`0.9106`) vs. Random Forest (`0.9018`).* | *Holdout Precision-Recall curves compared against the `0.33` positive class baseline.* |

| Logistic Regression Confusion Matrix | 5-Fold Cross-Validation Comparison |
| :---: | :---: |
| ![Logistic Regression Confusion Matrix](results/charts/09_confusion_matrix_logistic_regression.png) | ![Cross-Validation Score Comparison](results/charts/14_cv_score_comparison.png) |
| *Selected Logistic Regression holdout matrix (`226` TN, `44` FP, `24` FN, `106` TP).* | *Mean ± 1 SD scores across 5 stratified training folds for all five metrics.* |

Additional model evaluation charts saved in `results/charts/`: `10_confusion_matrix_random_forest.png` and `13_model_performance_comparison.png`.

---

## Project Folder Structure

```text
customer-churn-prediction/
│
├── .streamlit/
│   └── config.toml                          # Streamlit browser & Royal Luxe theme configuration
│
├── assets/
│   ├── churnsense_full_logo.png             # Full brand logo (sidebar card & README header)
│   ├── churnsense_icon.png                  # Symbol-only icon (hero banner left)
│   └── favicon.png                          # Symbol-only browser favicon
│
├── data/
│   └── customer_churn.csv                   # Synthetic telecom dataset (2,000 rows x 21 columns)
│
├── models/
│   ├── best_model.pkl                       # Selected Logistic Regression Pipeline (Joblib)
│   ├── logistic_regression.pkl              # Trained Logistic Regression Pipeline
│   ├── preprocessor.pkl                     # Fitted ColumnTransformer (train-only fit)
│   └── random_forest.pkl                    # Trained Random Forest Pipeline
│
├── notebooks/                               # Directory reserved for exploratory notebooks
│
├── results/
│   ├── charts/                              # 14 Royal Luxe EDA & model evaluation PNG charts
│   ├── dataset_report.txt                   # Schema, summary stats, and target counts
│   ├── model_comparison.csv                 # Holdout metrics comparison table
│   ├── model_evaluation_report.txt          # CV metrics, confusion matrices & classification reports
│   ├── preprocessing_report.txt             # Feature selection, 45 transformed names & leakage audit
│   ├── train_test_summary.txt               # Stratified split & scaling verification summary
│   └── training_report.txt                  # Reproducibility, model configs & synthetic data notes
│
├── screenshots/
│   ├── 01_overview.png                      # Overview dashboard screenshot
│   ├── 02_customer_churn_prediction.png     # Prediction form & gauge screenshot
│   ├── 03_customer_analytics.png            # Filtered customer analytics screenshot
│   ├── 04_model_performance.png             # Model comparison & curves screenshot
│   └── 05_project_information.png           # Project information page screenshot
│
├── src/
│   ├── generate_data.py                     # Synthetic dataset generator, report & EDA charts
│   ├── preprocess.py                        # Leak-free ColumnTransformer & stratified split
│   ├── train_model.py                       # 5-fold CV training, evaluation & model export
│   └── predict.py                           # Validated inference, risk tiering & recommendations
│
├── tests/
│   ├── test_dataset.py                      # Dataset schema & quality tests (11 tests)
│   ├── test_preprocessing.py                # Split, scaling, encoding & leakage tests (10 tests)
│   ├── test_model_training.py               # Training, serialization & metric tests (8 tests)
│   └── test_prediction.py                   # Prediction, probability & validation tests (5 tests)
│
├── .gitignore                               # Git exclusion rules
├── app.py                                   # Five-page Streamlit application
├── README.md                                # Project documentation
├── requirements.txt                         # Runtime dependencies for Streamlit deployment
└── requirements-dev.txt                     # Development, plotting & testing dependencies
```

---

## Installation and Setup

1. **Clone the GitHub repository:**
   ```bash
   git clone https://github.com/misbba/ChurnSense-AI.git
   cd ChurnSense-AI
   ```

2. **Create a Python virtual environment:**
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment on Windows:**
   ```powershell
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   ```
   *(If using Command Prompt, run `.venv\Scripts\activate.bat`; on macOS/Linux, run `source .venv/bin/activate`.)*

4. **Install dependencies:**
   ```bash
   # Runtime dependencies for running the Streamlit app
   pip install -r requirements.txt

   # Optional: full development, training, charting & pytest dependencies
   pip install -r requirements-dev.txt
   ```

---

## Running the Application

1. **Start the Streamlit dashboard from the project root:**
   ```bash
   python -m streamlit run app.py
   ```

2. Open **`http://localhost:8501`** in your web browser (Streamlit opens it automatically in local default mode).

3. *(Optional)* Run from **IntelliJ IDEA**: open the project folder, select **`ChurnSense AI – Streamlit Dashboard`** in the top-right Run Configuration dropdown, and click **Run**.

4. *(Optional)* Re-run individual pipeline or test commands:
   ```bash
   python src/generate_data.py
   python src/preprocess.py
   python src/train_model.py
   python -m pytest -v
   ```

---

## Live Demo

Access the deployed **ChurnSense AI** Streamlit web application directly in your browser:

- **Live Application:** [https://churnsense-ai-k783kdfw2qmgbbwgkfejtv.streamlit.app/](https://churnsense-ai-k783kdfw2qmgbbwgkfejtv.streamlit.app/)

---

## GitHub Repository

Explore the complete source code, trained model artifacts, reports, and test suites on GitHub:

- **GitHub Repository:** [https://github.com/misbba/ChurnSense-AI](https://github.com/misbba/ChurnSense-AI)

---

## Testing and Validation

Automated testing is implemented across four `pytest` suites under [`tests/`](tests) and executed with:

```bash
python -m pytest -v
```

**Verified Result:** **`34 passed`** (`0 failed`, `0 skipped`):

| Test File | Tests | Scope Verified |
| :--- | :---: | :--- |
| [`tests/test_dataset.py`](tests/test_dataset.py) | `11` | Dataset file existence, exact `2,000`-row count, `21` required columns, unique `customerID`s, zero duplicates/missing values, valid numeric ranges, `TotalCharges` consistency, service dependencies, report & 8 EDA charts. |
| [`tests/test_preprocessing.py`](tests/test_preprocessing.py) | `10` | Schema loading, target separation, `customerID` exclusion, `(1600, 45)` / `(400, 45)` split shapes, stratification, median/mode imputation, unseen category handling, train-only `StandardScaler`, Joblib serialization, and zero data leakage. |
| [`tests/test_model_training.py`](tests/test_model_training.py) | `8` | Successful training of Logistic Regression and Random Forest, Joblib save/load, valid `{0, 1}` predictions, `[0, 1]` probabilities, valid metrics & ROC-AUC, best-model selection matching `best_model.pkl`, reports/charts, and zero test leakage. |
| [`tests/test_prediction.py`](tests/test_prediction.py) | `5` | `best_model.pkl` loading, exact `19`-feature schema alignment, high-risk vs. low-risk predictions & probability bounds, risk tier thresholds (`Low` / `Medium` / `High`), and rejection of invalid or inconsistent inputs. |

---

## Future Enhancements

- Add batch CSV upload scoring in the dashboard so retention teams can evaluate and export risk tiers for multiple customers at once.
- Add per-customer feature-contribution explanations (for example, Logistic Regression log-odds contributions or SHAP values) alongside each prediction.
- Evaluate threshold tuning and additional gradient-boosted classifiers (such as `HistGradientBoostingClassifier` or XGBoost) on real-world telecom billing datasets.
- Add automated CI/CD testing via GitHub Actions on pull requests and commits to `main`.

---

## Learning Outcomes

- Designing leakage-free preprocessing and classification workflows using Scikit-learn `ColumnTransformer`, `Pipeline`, and `StratifiedKFold` cross-validation.
- Evaluating imbalanced churn models using Recall, F1-score, ROC-AUC, Precision-Recall curves, and confusion matrices rather than relying on accuracy alone.
- Separating data generation (`src/generate_data.py`), preprocessing (`src/preprocess.py`), training (`src/train_model.py`), validated inference (`src/predict.py`), and presentation (`app.py`).
- Writing defensive schema/dependency validation and automated `pytest` verification (`34` tests) to ensure production reliability.
- Deploying and configuring a multi-page Streamlit analytics application with custom branding and environment pinning (`requirements.txt` / `.streamlit/config.toml`).

---

## Conclusion

**ChurnSense AI** demonstrates an end-to-end, testable, and deployment-ready machine learning solution for telecom customer churn prediction. By combining leak-free preprocessing, interpretable Logistic Regression scoring (`0.9106` ROC-AUC, `81.54%` Recall), automated `pytest` validation, and a cohesive **Royal Luxe Analytics** Streamlit dashboard, the project turns raw customer attributes into clear retention risk intelligence.

---

## Author

- **GitHub:** [https://github.com/misbba](https://github.com/misbba)
