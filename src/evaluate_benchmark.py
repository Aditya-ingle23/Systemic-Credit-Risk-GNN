"""Rigorous zero-leakage M.Tech benchmark comparing Tabular Baselines vs. Temporal HeteroGNN."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.gnn_model import (
    DEFAULT_GNN_PATH,
    build_temporal_graph_view,
    find_optimal_f1_threshold,
    load_trained_gnn,
)
from src.graph_builder import DEFAULT_GRAPH_OUT
from train import DATA_PATH, METRICS_PATH, build_preprocessors, load_and_clean_data

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.05) -> float:
    """Compute maximum recall achieved while keeping False Positive Rate <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = fpr <= max_fpr
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute standardized classification, ranking, and risk-control metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "model": model_name,
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_at_5pct_fpr": recall_at_fpr(y_true, y_prob, max_fpr=0.05),
        "confusion_matrix": cm.tolist(),
    }


def _count_contagion_neighbors(data: Any, borrower_idx: int) -> dict[str, int]:
    """Count defaulted neighbors across co-guarantor, shared-device, and B2B account links."""
    y_np = data["borrower"].y.numpy()

    # 1. Co-guarantors (both directions)
    guar_neighbors: set[int] = set()
    for et in [("borrower", "guarantees", "borrower"), ("borrower", "rev_guarantees", "borrower")]:
        if et in data.edge_types:
            ei = data[et].edge_index.numpy()
            dsts = ei[1, ei[0] == borrower_idx]
            guar_neighbors.update(int(x) for x in dsts if x != borrower_idx)

    # 2. Shared devices (2-hop: borrower -> device -> other borrowers)
    dev_neighbors: set[int] = set()
    dev_ei = data["borrower", "shares_device", "device"].edge_index.numpy()
    rev_dev_ei = data["device", "rev_shares_device", "borrower"].edge_index.numpy()
    my_devs = dev_ei[1, dev_ei[0] == borrower_idx]
    for d in my_devs:
        co_users = rev_dev_ei[1, rev_dev_ei[0] == d]
        dev_neighbors.update(int(x) for x in co_users if x != borrower_idx)

    # 3. B2B account transfers (account index == borrower index)
    tr_neighbors: set[int] = set()
    for et in [("account", "transfers_to", "account"), ("account", "rev_transfers_to", "account")]:
        if et in data.edge_types:
            ei = data[et].edge_index.numpy()
            dsts = ei[1, ei[0] == borrower_idx]
            tr_neighbors.update(int(x) for x in dsts if x != borrower_idx)

    return {
        "defaulted_guarantors": int(sum(1 for n in guar_neighbors if y_np[n] == 1)),
        "defaulted_device_peers": int(sum(1 for n in dev_neighbors if y_np[n] == 1)),
        "defaulted_b2b_peers": int(sum(1 for n in tr_neighbors if y_np[n] == 1)),
        "total_connected_borrowers": len(guar_neighbors | dev_neighbors | tr_neighbors),
    }


def _load_xgb_best_params() -> dict[str, Any]:
    """Load tuned XGBoost hyperparameters from baseline metrics if present."""
    defaults = {
        "n_estimators": 350,
        "max_depth": 5,
        "learning_rate": 0.08,
        "subsample": 0.9,
        "colsample_bytree": 0.85,
        "min_child_weight": 4,
        "gamma": 1.0,
    }
    if METRICS_PATH.exists():
        saved = json.loads(METRICS_PATH.read_text(encoding="utf-8")).get("best_params", {})
        for k, v in saved.items():
            clean_k = k.replace("classifier__", "")
            defaults[clean_k] = v
    return defaults


def run_benchmark(
    csv_path: Path = DATA_PATH,
    graph_path: Path = DEFAULT_GRAPH_OUT,
    gnn_path: Path = DEFAULT_GNN_PATH,
    reports_dir: Path = REPORTS_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Train tabular baselines on the exact temporal train split and benchmark against HeteroGNN."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(csv_path).reset_index(drop=True)
    data = torch.load(graph_path, weights_only=False)
    assert len(df) == data["borrower"].num_nodes, "Dataset rows must align 1-to-1 with HeteroData borrower nodes."

    train_mask = data["borrower"].train_mask.numpy()
    val_mask = data["borrower"].val_mask.numpy()
    test_mask = data["borrower"].test_mask.numpy()

    X = df.drop("loan_status", axis=1)
    y = df["loan_status"].to_numpy()

    X_train, y_train = X.iloc[train_mask], y[train_mask]
    X_val, y_val = X.iloc[val_mask], y[val_mask]
    X_test, y_test = X.iloc[test_mask], y[test_mask]

    neg, pos = np.bincount(y_train)
    scale_weights = float(neg / max(1, pos))
    preprocessor_lr, preprocessor_xg = build_preprocessors()
    xgb_params = _load_xgb_best_params()

    tabular_models = {
        "Logistic Regression": Pipeline(
            [
                ("preprocessor", preprocessor_lr),
                ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", preprocessor_xg),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=14,
                        min_samples_leaf=3,
                        class_weight="balanced",
                        n_jobs=1,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Calibrated XGBoost (Tabular)": CalibratedClassifierCV(
            Pipeline(
                [
                    ("preprocessor", preprocessor_xg),
                    (
                        "classifier",
                        XGBClassifier(
                            scale_pos_weight=scale_weights,
                            eval_metric="logloss",
                            random_state=seed,
                            n_jobs=-1,
                            **xgb_params,
                        ),
                    ),
                ]
            ),
            method="sigmoid",
            cv=5,
        ),
    }

    results: list[dict[str, Any]] = []
    test_probs_by_model: dict[str, np.ndarray] = {}
    val_probs_by_model: dict[str, np.ndarray] = {}
    thresholds_by_model: dict[str, float] = {}

    for name, model in tabular_models.items():
        print(f"Fitting tabular baseline on temporal train split: {name}...")
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]
        thresh = find_optimal_f1_threshold(y_val, val_prob)

        val_probs_by_model[name] = val_prob
        test_probs_by_model[name] = test_prob
        thresholds_by_model[name] = thresh
        results.append(evaluate_predictions(name, y_test, test_prob, thresh))

    # Evaluate Temporal HeteroGNN on val and test views
    gnn_model, ckpt = load_trained_gnn(data, gnn_path)
    cutoffs = ckpt["temporal_cutoffs"]
    decay_lambda = float(ckpt["config"]["decay_lambda"])

    val_data, val_ea = build_temporal_graph_view(data, cutoffs["val_max"], decay_lambda=decay_lambda)
    test_data, test_ea = build_temporal_graph_view(data, cutoffs["test_max"], decay_lambda=decay_lambda)

    with torch.no_grad():
        gnn_val_logits = gnn_model(val_data.x_dict, val_data.edge_index_dict, val_ea)["borrower"]
        gnn_val_prob = torch.sigmoid(gnn_val_logits).numpy()[val_mask]

        gnn_test_logits = gnn_model(test_data.x_dict, test_data.edge_index_dict, test_ea)["borrower"]
        gnn_test_prob = torch.sigmoid(gnn_test_logits).numpy()[test_mask]

    gnn_thresh = float(ckpt["best_threshold"])
    val_probs_by_model["Temporal HeteroGNN"] = gnn_val_prob
    test_probs_by_model["Temporal HeteroGNN"] = gnn_test_prob
    thresholds_by_model["Temporal HeteroGNN"] = gnn_thresh
    results.append(evaluate_predictions("Temporal HeteroGNN", y_test, gnn_test_prob, gnn_thresh))

    # Hybrid Ensemble (50% Calibrated XGBoost + 50% Temporal HeteroGNN)
    xgb_name = "Calibrated XGBoost (Tabular)"
    hyb_val_prob = 0.5 * val_probs_by_model[xgb_name] + 0.5 * gnn_val_prob
    hyb_test_prob = 0.5 * test_probs_by_model[xgb_name] + 0.5 * gnn_test_prob
    hyb_thresh = find_optimal_f1_threshold(y_val, hyb_val_prob)
    results.append(evaluate_predictions("Hybrid (XGBoost + HeteroGNN)", y_test, hyb_test_prob, hyb_thresh))

    # Identify Contagion Wins: actual defaulters missed by XGBoost (Low Risk) but caught by HeteroGNN (High Risk)
    test_indices = np.where(test_mask)[0]
    xgb_probs = test_probs_by_model[xgb_name]
    xgb_thresh = thresholds_by_model[xgb_name]

    contagion_cases: list[dict[str, Any]] = []
    for pos_idx, global_b_id in enumerate(test_indices):
        if y_test[pos_idx] == 1 and xgb_probs[pos_idx] < xgb_thresh and gnn_test_prob[pos_idx] >= gnn_thresh:
            row = df.iloc[global_b_id]
            nbr_info = _count_contagion_neighbors(test_data, int(global_b_id))
            contagion_cases.append(
                {
                    "borrower_id": int(global_b_id),
                    "actual_loan_status": 1,
                    "xgb_prob": round(float(xgb_probs[pos_idx]), 4),
                    "xgb_threshold": round(float(xgb_thresh), 4),
                    "gnn_prob": round(float(gnn_test_prob[pos_idx]), 4),
                    "gnn_threshold": round(float(gnn_thresh), 4),
                    "prob_lift": round(float(gnn_test_prob[pos_idx] - xgb_probs[pos_idx]), 4),
                    "person_age": int(row["person_age"]),
                    "person_income": float(row["person_income"]),
                    "loan_amnt": float(row["loan_amnt"]),
                    "loan_grade": str(row["loan_grade"]),
                    "loan_intent": str(row["loan_intent"]),
                    **nbr_info,
                }
            )

    contagion_cases.sort(key=lambda item: item["prob_lift"], reverse=True)

    # Also record cases caught by XGBoost vs missed by both for completeness
    missed_by_xgb_total = int(np.sum((y_test == 1) & (xgb_probs < xgb_thresh)))
    caught_by_gnn_only = len(contagion_cases)

    summary_df = pd.DataFrame(
        [
            {
                "Model": r["model"],
                "Threshold": round(r["threshold"], 4),
                "ROC-AUC": round(r["roc_auc"], 4),
                "PR-AUC": round(r["pr_auc"], 4),
                "F1-Score": round(r["f1_score"], 4),
                "Precision": round(r["precision"], 4),
                "Recall": round(r["recall"], 4),
                "Recall@5%FPR": round(r["recall_at_5pct_fpr"], 4),
                "Accuracy": round(r["accuracy"], 4),
            }
            for r in results
        ]
    )

    csv_path_out = reports_dir / "benchmark_comparison.csv"
    json_path_out = reports_dir / "benchmark_comparison.json"
    contagion_csv_out = reports_dir / "contagion_cases.csv"

    summary_df.to_csv(csv_path_out, index=False)
    pd.DataFrame(contagion_cases).to_csv(contagion_csv_out, index=False)

    report_payload = {
        "split_sizes": {
            "train": int(train_mask.sum()),
            "val": int(val_mask.sum()),
            "test": int(test_mask.sum()),
            "test_default_rate": float(y_test.mean()),
        },
        "models": results,
        "contagion_detection_analysis": {
            "defaulters_missed_by_tabular_xgb": missed_by_xgb_total,
            "defaulters_missed_by_xgb_but_caught_by_gnn": caught_by_gnn_only,
            "recovery_rate_on_xgb_misses": float(caught_by_gnn_only / max(1, missed_by_xgb_total)),
            "top_10_contagion_wins": contagion_cases[:10],
        },
    }
    json_path_out.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    print("\n=== ZERO-LEAKAGE TEMPORAL BENCHMARK RESULTS ===")
    print(summary_df.to_string(index=False))
    print(
        f"\nContagion Wins: Tabular XGBoost missed {missed_by_xgb_total} test defaulters; "
        f"Temporal HeteroGNN caught {caught_by_gnn_only} of them ({caught_by_gnn_only / max(1, missed_by_xgb_total):.1%})."
    )
    print(f"Saved reports -> {csv_path_out}, {json_path_out}, {contagion_csv_out}")
    return report_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Tabular ML Baselines vs. Temporal HeteroGNN.")
    parser.add_argument("--csv", type=Path, default=DATA_PATH)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH_OUT)
    parser.add_argument("--gnn", type=Path, default=DEFAULT_GNN_PATH)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    run_benchmark(csv_path=args.csv, graph_path=args.graph, gnn_path=args.gnn, reports_dir=args.reports_dir)


if __name__ == "__main__":
    main()
