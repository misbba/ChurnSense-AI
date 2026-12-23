# Customer Churn Prediction Using Machine Learning

**Skillinf Internship Final Project**

An intermediate-level, end-to-end machine learning application designed to predict customer churn, estimate churn probabilities, classify customer retention risk, and deliver interactive analytics through a luxury-themed Streamlit dashboard.

---

## Project Objectives

- Predict whether a customer is likely to leave a service based on customer profile and historical behavioral data.
- Compute calibrated churn probability scores for individual customers and batch records.
- Categorize customers into actionable risk tiers (Low, Medium, High Risk).
- Provide exploratory data analysis (EDA) and visual insights.
- Compare multiple machine learning classifiers and evaluate performance using standard metrics.

---

## Technology Stack

- **Language:** Python 3 (verified on Python 3.13.5)
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **Notebooks:** Jupyter Notebook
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
├── app.py              # Streamlit dashboard entry point (planned)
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
5. **`app.py`**: Planned Streamlit web interface styled with the Royal Luxe Analytics design system.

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

## Project Status

- **Phase 1 – Project Setup & Environment Verification:** Complete.
- **Phase 2 – Dataset Creation & Validation:** Complete (2,000 synthetic records generated, documented, visualized in Royal Luxe Analytics palette, and verified via `tests/test_dataset.py`).
- **Phase 3+:** Pending approval.
