# Explainable Credit Risk Assessment using SHAP

An end-to-end machine learning and web application project for predicting consumer loan default risk using **Calibrated XGBoost** and explaining individual decisions with **SHAP (SHapley Additive exPlanations)**.

## Project Overview

Financial institutions require both accurate default risk scoring and transparent, auditable reasons behind each lending decision. This project trains and compares a baseline Logistic Regression model against a hyperparameter-tuned, probability-calibrated XGBoost pipeline, optimizes the decision threshold via out-of-fold Precision-Recall F1 analysis, and serves real-time predictions with per-applicant SHAP feature attributions through a FastAPI web interface.

## Repository Structure

```text
├── Credit_Risk.ipynb      # Exploratory data analysis, modeling, calibration, & SHAP plots
├── train.py               # Reproducible CLI training pipeline & artifact generator
├── main.py                # FastAPI backend serving predictions + local SHAP attributions
├── static/
│   ├── index.html         # Loan assessment input form and verdict/SHAP layout
│   ├── script.js          # Client-side validation, API integration, and SHAP bar rendering
│   └── style.css          # Responsive dark theme UI styling
├── tests/
│   └── test_app.py        # FastAPI integration & validation tests
├── credit_risk_dataset.csv
├── credit_risk_model.pkl  # Saved CalibratedClassifierCV(XGBoost Pipeline)
├── best_threshold.pkl     # Saved F1-optimal decision threshold
├── model_metrics.json     # Cross-validation, test metrics, and global SHAP summary
├── requirements.txt
├── render.yaml
└── runtime.txt
```

## Methodology

1. **Data Validation & Cleaning**: Removes duplicate records, enforces realistic bounds on `person_age` (18–100), `person_income` (> 0), `loan_amnt` (> 0), `loan_percent_income` (0–1), and `person_emp_length` (`<= person_age - 14` and `<= 60`), while preserving missing values for median imputation inside scikit-learn pipelines.
2. **Preprocessing Pipelines**: Separate `ColumnTransformer` pipelines for Logistic Regression (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) and XGBoost (`SimpleImputer` + `OneHotEncoder`).
3. **Imbalance Handling & Tuning**: Applies `scale_pos_weight` (`neg / pos`) and tunes XGBoost with `RandomizedSearchCV` optimizing `average_precision` (PR-AUC) using 5-fold `StratifiedKFold`.
4. **Probability Calibration & Threshold Tuning**: Applies Platt scaling (`CalibratedClassifierCV(..., method="sigmoid")`) and selects the F1-optimal decision threshold from out-of-fold calibrated training probabilities to avoid test-set leakage.
5. **Global & Local Explainability (SHAP)**: Uses `shap.TreeExplainer` to quantify feature impacts globally in the notebook and locally per applicant in the `/predict` API response, aggregated back to the 11 input fields.

## Local Setup & Usage

1. Create and activate a Python 3.12 virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) Re-train the model and regenerate `credit_risk_model.pkl`, `best_threshold.pkl`, and `model_metrics.json`:
   ```bash
   python train.py --n-iter 50
   ```
4. Start the FastAPI server:
   ```bash
   uvicorn main:app --reload
   ```
5. Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
pytest -v
```

## API Endpoints

- `GET /health` — Service readiness and loaded threshold.
- `GET /model-info` — Threshold, feature labels, and saved evaluation metrics.
- `POST /predict` — Returns `default_probability`, `default_prediction`, `threshold`, `Result`, and `shap_contributions`.
