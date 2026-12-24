<p align="center">
  <img src="assets/churnsense_full_logo.png" alt="ChurnSense AI Logo" width="380" />
</p>

# ChurnSense AI – Customer Churn Prediction Using Machine Learning

**Skillinf Internship Final Project**

An intermediate-level, end-to-end machine learning application designed to predict customer churn, estimate calibrated churn probabilities, classify customer retention risk, and deliver interactive analytics through a luxury-themed **Royal Luxe Analytics** Streamlit dashboard.

---

## Project Objectives

- Predict whether a customer is likely to leave a service based on customer profile and historical behavioral data.
- Compute calibrated churn probability scores for individual customers and batch records.
- Categorize customers into actionable risk tiers (Low, Medium, High Risk).
- Provide exploratory data analysis (EDA) and visual insights.
- Compare multiple machine learning classifiers and evaluate performance using standard metrics.

---

## Key Features

- **Executive Overview:** Live KPI summary (total, churned, retained customers, churn rate), Plotly churn distribution & split charts, and automated business insights.
- **Interactive Churn Prediction:** 19-feature customer input form with strict schema validation, live inference via `models/best_model.pkl` (Logistic Regression), probability percentage & risk gauge, Low/Medium/High risk tiering, and tailored retention recommendations.
- **Customer Analytics:** Multi-dimensional filtering across contract type, internet service, payment method, and tenure with interactive Plotly visualizations.
- **Model Performance Comparison:** Holdout & 5-fold cross-validation metrics comparing Logistic Regression and Random Forest across Accuracy, Precision, Recall, F1-score, and ROC-AUC, with ROC/PR curves and confusion matrices.

---

## Technology Stack

- **Language:** Python 3 (verified on Python 3.13.5)
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Notebooks:** Jupyter Notebook
- **Testing:** Pytest
- **Version Control:** Git & GitHub

---

## UI Theme – Royal Luxe Analytics

All dashboard components and visual charts adhere strictly to the **Royal Luxe Analytics** palette:

| Role | Color Name | Hex Code |
| :--- | :--- | :--- |
| Sidebar / Primary Dark | Deep Burgundy | `#351525` |
| Secondary Accent | Wine | `#57263D` |
| Muted Highlight / Rose | Dusty Rose | `#A65D78` |
| Primary Accent / Gold | Champagne Gold | `#C6A15B` |
| Main Background | Warm Ivory | `#F5EFE7` |
| Card / Surface Neutral | Soft Beige | `#E6D8CE` |

---

## Project Structure

```text
customer-churn-prediction/
├── assets/             # Brand logos and favicon (`churnsense_full_logo.png`, `churnsense_icon.png`, `favicon.png`)
├── data/               # Raw and processed datasets (Phase 2)
├── notebooks/          # Exploratory data analysis & prototyping notebooks
├── src/                # Modular ML pipeline source code
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── predict.py
├── models/             # Serialized preprocessors and trained models
├── results/            # Model evaluation metrics and comparison outputs
│   └── charts/         # Saved evaluation and EDA visualizations
├── tests/              # Unit and integration tests
├── screenshots/        # Application UI screenshots
├── app.py              # Streamlit dashboard entry point (Royal Luxe Analytics)
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── .gitignore          # Git exclusion rules
```

---

## Module Architecture (`src/`)

1. **`src/generate_data.py`**: Generates a realistic, reproducible synthetic customer churn dataset and saves raw data to `data/`.
2. **`src/preprocess.py`**: Handles data cleaning, feature engineering, encoding, scaling, train/test splitting, and preprocessing pipeline persistence.
3. **`src/train_model.py`**: Trains and evaluates multiple classification models, compares metrics (Accuracy, Precision, Recall, F1, ROC-AUC), saves comparison charts to `results/charts/`, and exports the best model to `models/`.
4. **`src/predict.py`**: Loads saved preprocessing and model artifacts to perform single or batch churn prediction, probability estimation, and risk-tier classification.
5. **`app.py`**: Interactive Streamlit web dashboard styled with the Royal Luxe Analytics design system.

---

## Environment Setup & IDE Compatibility

- **Python Interpreter:** `C:\Program Files\Python313\python.exe` (Python 3.13.5, 64-bit)
- **IntelliJ IDEA:** Open the `customer-churn-prediction` directory as a Python project and configure the Project SDK to Python 3.13 (`C:\Program Files\Python313\python.exe`) or a dedicated virtual environment.
- **Antigravity:** Set `customer-churn-prediction` as the active workspace folder.

Install dependencies if setting up in a fresh environment:

```bash
pip install -r requirements.txt
```

---

## Dataset Overview (Phase 2)

- **File:** `data/customer_churn.csv`
- **Size:** 2,000 customer records × 21 features (0 missing values, 0 duplicate rows)
- **Target Distribution:** `Churn = No`: 1,349 (67.45%) | `Churn = Yes`: 651 (32.55%)
- **Report & Visuals:** `results/dataset_report.txt` and 8 Royal Luxe Analytics EDA charts in `results/charts/`

> **Synthetic Data Disclaimer:** All customer records in `data/customer_churn.csv` are **synthetically generated** using Python, Pandas, and NumPy (`random_state=42`) to model realistic telecom churn behaviors for educational and machine learning prototyping purposes. No real customer PII is used.

### Feature Descriptions

| # | Feature | Type | Description |
| :- | :--- | :--- | :--- |
| 1 | `customerID` | String | Unique customer identifier (`CUST-0001` to `CUST-2000`) |
| 2 | `gender` | Categorical | Customer gender (`Male`, `Female`) |
| 3 | `SeniorCitizen` | Binary (`0`/`1`) | Whether the customer is a senior citizen (`1`) or not (`0`) |
| 4 | `Partner` | Categorical | Whether the customer has a partner (`Yes`, `No`) |
| 5 | `Dependents` | Categorical | Whether the customer has dependents (`Yes`, `No`) |
| 6 | `tenure` | Integer | Number of months the customer has stayed with the company (`1`–`72`) |
| 7 | `PhoneService` | Categorical | Whether the customer has phone service (`Yes`, `No`) |
| 8 | `MultipleLines` | Categorical | Whether the customer has multiple phone lines (`Yes`, `No`, `No phone service`) |
| 9 | `InternetService` | Categorical | Customer internet provider type (`DSL`, `Fiber optic`, `No`) |
| 10 | `OnlineSecurity` | Categorical | Online security add-on (`Yes`, `No`, `No internet service`) |
| 11 | `OnlineBackup` | Categorical | Online backup add-on (`Yes`, `No`, `No internet service`) |
| 12 | `DeviceProtection` | Categorical | Device protection add-on (`Yes`, `No`, `No internet service`) |
| 13 | `TechSupport` | Categorical | Technical support add-on (`Yes`, `No`, `No internet service`) |
| 14 | `StreamingTV` | Categorical | Streaming TV add-on (`Yes`, `No`, `No internet service`) |
| 15 | `StreamingMovies` | Categorical | Streaming movies add-on (`Yes`, `No`, `No internet service`) |
| 16 | `Contract` | Categorical | Contract term (`Month-to-month`, `One year`, `Two year`) |
| 17 | `PaperlessBilling` | Categorical | Whether the customer uses paperless billing (`Yes`, `No`) |
| 18 | `PaymentMethod` | Categorical | Payment method (`Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`) |
| 19 | `MonthlyCharges` | Float | Monthly subscription amount charged to the customer (`$18.25`–`$118.75`) |
| 20 | `TotalCharges` | Float | Cumulative amount charged over tenure (`$18.25`–`$8,954.27`) |
| 21 | `Churn` | Categorical (Target) | Whether the customer left the service (`Yes`, `No`) |

### Dataset Generation & Validation

Regenerate the synthetic dataset, summary report, and EDA charts:

```bash
python src/generate_data.py
```

Run the Phase 2 dataset validation suite:

```bash
python -m pytest tests/test_dataset.py -v
```

---

## Installation & Running the Application

1. Clone or open the `customer-churn-prediction` project folder.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit dashboard locally:

```bash
streamlit run app.py
```

4. Run the complete test suite:

```bash
python -m pytest -v
```

---

## Application Screenshots

All five final dashboard screenshots are stored in `screenshots/`:

### 1. Overview
![ChurnSense AI Overview](screenshots/01_overview.png)

### 2. Customer Churn Prediction
![ChurnSense AI Customer Churn Prediction](screenshots/02_customer_churn_prediction.png)

### 3. Customer Analytics
![ChurnSense AI Customer Analytics](screenshots/03_customer_analytics.png)

### 4. Model Performance
![ChurnSense AI Model Performance](screenshots/04_model_performance.png)

### 5. Project Information
![ChurnSense AI Project Information](screenshots/05_project_information.png)

---

## Project Status

- **Phase 1 – Project Setup & Environment Verification:** Complete.
- **Phase 2 – Dataset Creation & Validation:** Complete (2,000 synthetic records generated and verified).
- **Phase 3 – Data Preprocessing:** Complete (leak-free `ColumnTransformer` pipeline serialized to `models/preprocessor.pkl`).
- **Phase 4 – Model Development & Training:** Complete (Logistic Regression selected as `models/best_model.pkl` with ROC-AUC `0.9106`, Recall `0.8154`).
- **Phase 5 – Prediction Interface & Streamlit Dashboard:** Complete (interactive 5-page Royal Luxe Analytics dashboard, prediction validation suite, and screenshots).
- **Phase 6 – ChurnSense AI Logo Integration:** Complete (two-sided header with full logo on left and symbol-only icon on right, symbol-only favicon, and README branding).
- **Phase 7+:** Pending approval.
