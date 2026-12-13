"""Reproducible training pipeline for Explainable Credit Risk Assessment (XGBoost + SHAP)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.stats import randint, uniform
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "credit_risk_dataset.csv"
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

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


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load dataset and remove duplicates and physically invalid records while preserving NaNs for imputation."""
    df = pd.read_csv(csv_path)
    original_rows = len(df)

    cleaned = df.drop_duplicates().copy()
    cleaned = cleaned[(cleaned["person_age"] >= 18) & (cleaned["person_age"] <= 100)]
    cleaned = cleaned[(cleaned["person_income"] > 0) & (cleaned["loan_amnt"] > 0)]
    cleaned = cleaned[
        (cleaned["loan_percent_income"] >= 0) & (cleaned["loan_percent_income"] <= 1)
    ]

    # Preserve missing employment length / interest rate so the pipeline's median imputer handles them.
    valid_emp = cleaned["person_emp_length"].isna() | (
        (cleaned["person_emp_length"] >= 0)
        & (cleaned["person_emp_length"] <= 60)
        & (cleaned["person_emp_length"] <= cleaned["person_age"] - 14)
    )
    cleaned = cleaned[valid_emp]

    valid_rate = cleaned["loan_int_rate"].isna() | (
        (cleaned["loan_int_rate"] > 0) & (cleaned["loan_int_rate"] <= 40)
    )
    cleaned = cleaned[valid_rate]

    print(f"Loaded {original_rows} rows -> {len(cleaned)} rows after cleaning.")
    return cleaned


def build_preprocessors() -> tuple[ColumnTransformer, ColumnTransformer]:
    """Create preprocessing transformers for Logistic Regression and XGBoost."""
    cat_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor_lr = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_COLS,
            ),
            ("cat", cat_pipeline, CATEGORICAL_COLS),
        ]
    )

    preprocessor_xg = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC_COLS),
            ("cat", cat_pipeline, CATEGORICAL_COLS),
        ]
    )
    return preprocessor_lr, preprocessor_xg


def compute_metrics(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute classification and probability calibration metrics at the given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
    }


def optimize_f1_threshold(y_true: pd.Series, y_prob: np.ndarray) -> float:
    """Find the probability threshold that maximizes F1 score without test-set leakage."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def train(n_iter: int = 50, random_state: int = 42) -> None:
    """Run full training, calibration, threshold optimization, SHAP analysis, and artifact export."""
    df = load_and_clean_data(DATA_PATH)
    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    neg, pos = np.bincount(y_train)
    scale_weights = float(neg / pos)

    preprocessor_lr, preprocessor_xg = build_preprocessors()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # 1. Cross-validation comparison: Logistic Regression vs baseline XGBoost
    lr_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor_lr),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
        ]
    )
    xgb_baseline_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor_xg),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=5,
                    learning_rate=0.1,
                    scale_pos_weight=scale_weights,
                    eval_metric="logloss",
                    random_state=random_state,
                ),
            ),
        ]
    )

    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    cv_summary = {}
    for name, pipe in [("logistic_regression", lr_pipeline), ("xgboost_baseline", xgb_baseline_pipeline)]:
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        cv_summary[name] = {metric: float(res[f"test_{metric}"].mean()) for metric in scoring}
        print(f"[CV] {name}: ROC-AUC={cv_summary[name]['roc_auc']:.4f}, PR-AUC={cv_summary[name]['pr_auc']:.4f}, F1={cv_summary[name]['f1']:.4f}")

    # 2. Hyperparameter tuning for XGBoost
    xg_base = Pipeline(
        [
            ("preprocessor", preprocessor_xg),
            (
                "classifier",
                XGBClassifier(
                    scale_pos_weight=scale_weights,
                    eval_metric="logloss",
                    random_state=random_state,
                ),
            ),
        ]
    )

    param_dist = {
        "classifier__n_estimators": randint(150, 550),
        "classifier__max_depth": randint(3, 9),
        "classifier__learning_rate": uniform(0.02, 0.25),
        "classifier__subsample": uniform(0.65, 0.35),
        "classifier__colsample_bytree": uniform(0.65, 0.35),
        "classifier__min_child_weight": randint(1, 10),
        "classifier__gamma": uniform(0.0, 4.0),
    }

    search = RandomizedSearchCV(
        xg_base,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring="average_precision",
        n_jobs=1,
        random_state=random_state,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    print(f"Best CV PR-AUC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    # 3. Probability calibration (Platt scaling / sigmoid)
    calibrated_model = CalibratedClassifierCV(best_model, method="sigmoid", cv=5)
    calibrated_model.fit(X_train, y_train)

    # 4. Optimize decision threshold using out-of-fold calibrated probabilities on X_train (no test leakage)
    oof_calibrated_probs = cross_val_predict(
        CalibratedClassifierCV(best_model, method="sigmoid", cv=3),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    best_threshold = optimize_f1_threshold(y_train, oof_calibrated_probs)
    print(f"Optimized F1 threshold (OOF calibrated): {best_threshold:.4f}")

    # 5. Final evaluation on held-out test set
    lr_pipeline.fit(X_train, y_train)
    lr_test_probs = lr_pipeline.predict_proba(X_test)[:, 1]
    uncal_test_probs = best_model.predict_proba(X_test)[:, 1]
    cal_test_probs = calibrated_model.predict_proba(X_test)[:, 1]

    lr_metrics = compute_metrics(y_test, lr_test_probs, 0.5)
    uncal_metrics = compute_metrics(y_test, uncal_test_probs, 0.5)
    cal_metrics = compute_metrics(y_test, cal_test_probs, best_threshold)

    print("\n--- Test Set Evaluation (Calibrated Tuned XGBoost) ---")
    print(json.dumps(cal_metrics, indent=2))
    print(classification_report(y_test, (cal_test_probs >= best_threshold).astype(int)))

    # 6. Global SHAP feature importance summary (aggregated to original 11 features)
    preproc = best_model.named_steps["preprocessor"]
    clf = best_model.named_steps["classifier"]
    X_test_transformed = preproc.transform(X_test)
    feature_names = preproc.get_feature_names_out()
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_test_transformed)

    raw_features = NUMERIC_COLS + CATEGORICAL_COLS
    aggregated_importance = {col: 0.0 for col in raw_features}
    for idx, fname in enumerate(feature_names):
        col_shap = np.abs(shap_values[:, idx]).mean()
        if fname.startswith("num__"):
            orig_col = fname[len("num__") :]
            aggregated_importance[orig_col] += float(col_shap)
        elif fname.startswith("cat__"):
            rest = fname[len("cat__") :]
            for cat_col in CATEGORICAL_COLS:
                if rest.startswith(cat_col + "_"):
                    aggregated_importance[cat_col] += float(col_shap)
                    break

    sorted_importance = dict(
        sorted(aggregated_importance.items(), key=lambda item: item[1], reverse=True)
    )

    # 7. Save artifacts
    joblib.dump(calibrated_model, MODEL_PATH)
    joblib.dump(float(best_threshold), THRESHOLD_PATH)

    metrics_payload = {
        "dataset_rows_raw": int(len(pd.read_csv(DATA_PATH))),
        "dataset_rows_cleaned": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_imbalance_scale_pos_weight": scale_weights,
        "best_params": {
            k: (float(v) if isinstance(v, (np.floating, float)) else int(v))
            for k, v in search.best_params_.items()
        },
        "cv_summary": cv_summary,
        "test_metrics": {
            "logistic_regression": lr_metrics,
            "xgboost_tuned_uncalibrated": uncal_metrics,
            "xgboost_tuned_calibrated": cal_metrics,
        },
        "global_shap_importance": sorted_importance,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved model -> {MODEL_PATH.name}, threshold -> {THRESHOLD_PATH.name}, metrics -> {METRICS_PATH.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Credit Risk Assessment XGBoost model.")
    parser.add_argument("--n-iter", type=int, default=50, help="RandomizedSearchCV iterations.")
    args = parser.parse_args()
    train(n_iter=args.n_iter)
