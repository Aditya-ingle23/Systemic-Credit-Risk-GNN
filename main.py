"""FastAPI service for Explainable Credit Risk Assessment using Calibrated XGBoost and SHAP."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"
STATIC_DIR = BASE_DIR / "static"

NUMERIC_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_COLS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

FEATURE_LABELS = {
    "person_age": "Applicant Age",
    "person_income": "Annual Income",
    "person_home_ownership": "Home Ownership",
    "person_emp_length": "Employment Length",
    "loan_intent": "Loan Purpose",
    "loan_grade": "Loan Grade",
    "loan_amnt": "Loan Amount",
    "loan_int_rate": "Interest Rate",
    "loan_percent_income": "Loan-to-Income Ratio",
    "cb_person_default_on_file": "Prior Default on File",
    "cb_person_cred_hist_length": "Credit History Length",
}

CURRENCY_TO_USD = {
    "USD": 1.0,
    "INR": 1.0 / 85.0,
    "EUR": 1.09,
    "GBP": 1.27,
}

app_state: dict[str, Any] = {}


def _build_shap_bundles(model: Any) -> list[dict[str, Any]]:
    """Extract fitted pipeline(s) and TreeExplainer(s) from the loaded model."""
    if hasattr(model, "calibrated_classifiers_"):
        pipelines = [cc.estimator for cc in model.calibrated_classifiers_]
    else:
        pipelines = [model]

    bundles = []
    for pipe in pipelines:
        preprocessor = pipe.named_steps["preprocessor"]
        classifier = pipe.named_steps["classifier"]
        explainer = shap.TreeExplainer(classifier)
        bundles.append(
            {
                "preprocessor": preprocessor,
                "explainer": explainer,
                "feature_names": preprocessor.get_feature_names_out(),
            }
        )
    return bundles


def _compute_local_shap(input_df: pd.DataFrame, raw_values: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    """Compute per-feature SHAP contributions aggregated back to the 11 input fields."""
    bundles = app_state.get("shap_bundles", [])
    if not bundles:
        return 0.0, []

    all_features = NUMERIC_COLS + CATEGORICAL_COLS
    accumulated = {col: 0.0 for col in all_features}
    base_values: list[float] = []

    for bundle in bundles:
        transformed = bundle["preprocessor"].transform(input_df)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        shap_vals = bundle["explainer"].shap_values(transformed)
        if isinstance(shap_vals, list):
            row_shap = np.asarray(shap_vals[-1])[0]
        else:
            row_shap = np.asarray(shap_vals)[0]

        exp_val = bundle["explainer"].expected_value
        if isinstance(exp_val, (list, np.ndarray)):
            base_values.append(float(np.asarray(exp_val).ravel()[-1]))
        else:
            base_values.append(float(exp_val))

        for idx, fname in enumerate(bundle["feature_names"]):
            val = float(row_shap[idx])
            if fname.startswith("num__"):
                orig = fname[len("num__") :]
                if orig in accumulated:
                    accumulated[orig] += val
            elif fname.startswith("cat__"):
                rest = fname[len("cat__") :]
                for cat_col in CATEGORICAL_COLS:
                    if rest.startswith(cat_col + "_"):
                        accumulated[cat_col] += val
                        break

    n_folds = float(len(bundles))
    mean_base = float(sum(base_values) / n_folds)

    contributions = []
    for col in all_features:
        mean_shap = float(accumulated[col] / n_folds)
        contributions.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "value": raw_values[col],
                "shap_value": round(mean_shap, 4),
                "direction": "increases_risk" if mean_shap >= 0 else "decreases_risk",
            }
        )

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return round(mean_base, 4), contributions


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load trained model artifacts and initialize SHAP explainers at startup."""
    app_state["model"] = joblib.load(MODEL_PATH)
    app_state["threshold"] = float(joblib.load(THRESHOLD_PATH))
    app_state["shap_bundles"] = _build_shap_bundles(app_state["model"])
    app_state["metrics"] = (
        json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if METRICS_PATH.exists()
        else None
    )
    yield
    app_state.clear()


app = FastAPI(
    title="Explainable Credit Risk Assessment API",
    description="Loan default risk prediction with calibrated XGBoost probabilities and local SHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)


class LoanApplication(BaseModel):
    """Validated loan applicant features matching the training schema."""

    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years (18-100).")
    income_currency: Literal["USD", "INR", "EUR", "GBP"] = Field(
        default="USD", description="Currency of the applicant's annual income."
    )
    person_income: float = Field(..., gt=0, description="Annual income in selected currency.")
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: Optional[float] = Field(
        default=None, ge=0, le=60, description="Employment length in years (0-60)."
    )
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_currency: Literal["USD", "INR", "EUR", "GBP"] = Field(
        default="USD", description="Currency of the requested loan amount."
    )
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount in selected currency.")
    loan_int_rate: Optional[float] = Field(
        default=None, gt=0, le=40, description="Annual interest rate percentage (0-40)."
    )
    loan_percent_income: float = Field(
        ..., ge=0, le=1, description="Loan amount divided by annual income (0-1)."
    )
    cb_person_default_on_file: Literal["N", "Y"]
    cb_person_cred_hist_length: int = Field(
        ..., ge=0, le=60, description="Credit history length in years (0-60)."
    )

    @model_validator(mode="after")
    def validate_employment_and_amount(self) -> "LoanApplication":
        if (
            self.person_emp_length is not None
            and self.person_emp_length > self.person_age - 14
        ):
            raise ValueError(
                "Employment length cannot exceed applicant age minus 14 years."
            )
        loan_amnt_usd = self.loan_amnt * CURRENCY_TO_USD[self.loan_currency]
        if loan_amnt_usd > 500_000:
            raise ValueError(
                "Requested loan amount exceeds the $500,000 USD maximum limit."
            )
        person_income_usd = self.person_income * CURRENCY_TO_USD[self.income_currency]
        if person_income_usd > 10_000_000:
            raise ValueError(
                "Annual income exceeds the $10,000,000 USD maximum limit."
            )
        return self


@app.get("/health")
def health() -> dict[str, Any]:
    """Service readiness endpoint."""
    return {
        "status": "ok",
        "model_loaded": "model" in app_state,
        "threshold": app_state.get("threshold"),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return calibrated threshold, feature metadata, and evaluation metrics."""
    if "model" not in app_state:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {
        "threshold": app_state["threshold"],
        "features": FEATURE_LABELS,
        "metrics": app_state.get("metrics"),
    }


@app.post("/predict")
def predict(data: LoanApplication) -> dict[str, Any]:
    """Predict default probability, risk verdict, and per-feature SHAP contributions."""
    if "model" not in app_state:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    raw_payload = data.model_dump()
    income_currency = raw_payload.pop("income_currency", "USD")
    loan_currency = raw_payload.pop("loan_currency", "USD")

    person_income_usd = round(raw_payload["person_income"] * CURRENCY_TO_USD[income_currency], 2)
    loan_amnt_usd = round(raw_payload["loan_amnt"] * CURRENCY_TO_USD[loan_currency], 2)

    model_features = {
        **raw_payload,
        "person_income": person_income_usd,
        "loan_amnt": loan_amnt_usd,
    }
    input_df = pd.DataFrame([model_features])

    probability = float(app_state["model"].predict_proba(input_df)[:, 1][0])
    threshold = float(app_state["threshold"])
    prediction = int(probability >= threshold)
    verdict = "High Risk" if prediction == 1 else "Low Risk"

    base_value, shap_contributions = _compute_local_shap(input_df, raw_payload)

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": verdict,
        "risk_level": verdict,
        "income_currency": income_currency,
        "person_income_usd": person_income_usd,
        "loan_currency": loan_currency,
        "loan_amnt_usd": loan_amnt_usd,
        "shap_base_value": base_value,
        "shap_contributions": shap_contributions,
    }


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
