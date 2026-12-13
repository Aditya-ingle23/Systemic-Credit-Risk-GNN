"""FastAPI Inference & Systemic Contagion Simulation Service for Credit Risk Intelligence."""

from __future__ import annotations

import json
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch_geometric.data import HeteroData

from src.explainer import explain_borrower_contagion
from src.gnn_model import DEFAULT_GNN_PATH, build_temporal_graph_view, load_trained_gnn
from src.graph_builder import DEFAULT_GRAPH_OUT, DEFAULT_STATS_OUT
from train import CATEGORICAL_COLS, DATA_PATH, NUMERIC_COLS, load_and_clean_data

BASE_DIR = Path(__file__).resolve().parent.parent
TABULAR_MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
TABULAR_THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"
BENCHMARK_JSON_PATH = BASE_DIR / "reports" / "benchmark_comparison.json"

state: dict[str, Any] = {}


class NewApplicantInput(BaseModel):
    """Optional new loan applicant payload with relational graph links."""

    person_age: int = Field(..., ge=18, le=100)
    person_income: float = Field(..., gt=0, le=10_000_000)
    person_home_ownership: Literal["RENT", "MORTGAGE", "OWN", "OTHER"]
    person_emp_length: Optional[float] = Field(default=None, ge=0, le=60)
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, le=500_000)
    loan_int_rate: Optional[float] = Field(default=None, gt=0, le=40)
    loan_percent_income: float = Field(..., ge=0, le=1)
    cb_person_default_on_file: Literal["N", "Y"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=60)

    # Optional graph connections for inductive contagion scoring
    connected_borrower_ids: list[int] = Field(default_factory=list)
    merchant_id: Optional[int] = Field(default=None, ge=0)
    device_id: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def check_emp_vs_age(self) -> "NewApplicantInput":
        if self.person_emp_length is not None and self.person_emp_length > self.person_age - 14:
            raise ValueError("Employment length cannot exceed applicant age minus 14 years.")
        return self


class PredictRiskRequest(BaseModel):
    """Request body for /predict-risk: provide either ``borrower_id`` or ``applicant``."""

    borrower_id: Optional[int] = Field(default=None, ge=0)
    applicant: Optional[NewApplicantInput] = None
    explainer_epochs: int = Field(default=40, ge=10, le=200)

    @model_validator(mode="after")
    def validate_choice(self) -> "PredictRiskRequest":
        if self.borrower_id is None and self.applicant is None:
            raise ValueError("Provide either 'borrower_id' or 'applicant'.")
        return self


class SimulateShockRequest(BaseModel):
    """Request body for /simulate-shock stress-testing."""

    target_node_type: Literal["borrower", "merchant", "device", "account"]
    target_node_id: int = Field(..., ge=0)
    shock_intensity: float = Field(default=1.0, ge=0.2, le=2.5)
    max_hops: int = Field(default=3, ge=1, le=3)


def _fit_tabular_feature_encoders(df: pd.DataFrame) -> dict[str, Any]:
    num_imp = SimpleImputer(strategy="median").fit(df[NUMERIC_COLS])
    scaler = StandardScaler().fit(num_imp.transform(df[NUMERIC_COLS]))
    cat_imp = SimpleImputer(strategy="constant", fill_value="Missing").fit(df[CATEGORICAL_COLS])
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
        cat_imp.transform(df[CATEGORICAL_COLS])
    )
    feature_names = [f"num__{c}" for c in NUMERIC_COLS] + [
        f"cat__{n}" for n in ohe.get_feature_names_out(CATEGORICAL_COLS)
    ]
    return {
        "num_imp": num_imp,
        "scaler": scaler,
        "cat_imp": cat_imp,
        "ohe": ohe,
        "feature_names": feature_names,
    }


def _encode_applicant_tensor(row_dict: dict[str, Any]) -> torch.Tensor:
    enc = state["encoders"]
    row_df = pd.DataFrame([row_dict])
    num_arr = enc["scaler"].transform(enc["num_imp"].transform(row_df[NUMERIC_COLS]))
    cat_arr = enc["ohe"].transform(enc["cat_imp"].transform(row_df[CATEGORICAL_COLS]))
    vec = np.hstack([num_arr, cat_arr]).astype(np.float32)
    return torch.from_numpy(vec)


def _bfs_borrower_hops(
    graph_view: HeteroData,
    start_type: str,
    start_id: int,
    max_hops: int,
) -> dict[int, int]:
    """Find shortest hop distances from ``(start_type, start_id)`` to all reachable borrowers."""
    # Build lightweight adjacency map over (node_type, node_id)
    visited: set[tuple[str, int]] = {(start_type, start_id)}
    queue: deque[tuple[str, int, int]] = deque([(start_type, start_id, 0)])
    borrower_hops: dict[int, int] = {}

    # Pre-extract edge arrays for fast neighbor lookup
    adj_cache: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {
        nt: [] for nt in graph_view.node_types
    }
    for src_t, _, dst_t in graph_view.edge_types:
        ei = graph_view[src_t, _, dst_t].edge_index.numpy()
        adj_cache[src_t].append((dst_t, ei[0], ei[1]))

    while queue:
        cur_type, cur_id, dist = queue.popleft()
        if cur_type == "borrower" and not (cur_type == start_type and cur_id == start_id):
            if cur_id not in borrower_hops or dist < borrower_hops[cur_id]:
                borrower_hops[cur_id] = dist
        if dist >= max_hops:
            continue

        for nxt_type, src_arr, dst_arr in adj_cache[cur_type]:
            nbrs = dst_arr[src_arr == cur_id]
            for nxt_id in nbrs.tolist():
                key = (nxt_type, int(nxt_id))
                if key not in visited:
                    visited.add(key)
                    queue.append((nxt_type, int(nxt_id), dist + 1))

    return borrower_hops


def _apply_node_shock(
    graph_view: HeteroData,
    ea_dict: dict[tuple[str, str, str], torch.Tensor],
    target_type: str,
    target_id: int,
    shock_intensity: float,
) -> tuple[dict[str, torch.Tensor], dict[tuple[str, str, str], torch.Tensor]]:
    """Perturb target node features and incident edge weights to simulate sudden default shock."""
    x_shocked = {nt: graph_view[nt].x.clone() for nt in graph_view.node_types}
    ea_shocked = {et: ea_dict[et].clone() for et in graph_view.edge_types}

    enc = state["encoders"]
    fnames = enc["feature_names"]

    def _stress_borrower_row(b_idx: int) -> None:
        # Push interest rate, loan_percent_income, and prior default flag into severe distress
        for feat, val in [
            ("num__loan_int_rate", 2.5 * shock_intensity),
            ("num__loan_percent_income", 2.8 * shock_intensity),
            ("num__person_income", -1.5 * shock_intensity),
        ]:
            if feat in fnames:
                x_shocked["borrower"][b_idx, fnames.index(feat)] = float(val)
        if "cat__cb_person_default_on_file_Y" in fnames:
            x_shocked["borrower"][b_idx, fnames.index("cat__cb_person_default_on_file_Y")] = 1.0
        if "cat__cb_person_default_on_file_N" in fnames:
            x_shocked["borrower"][b_idx, fnames.index("cat__cb_person_default_on_file_N")] = 0.0
        if b_idx < x_shocked["account"].shape[0]:
            x_shocked["account"][b_idx, 2] = min(1.5, 1.0 + 0.25 * shock_intensity)

    if target_type in ("borrower", "account"):
        _stress_borrower_row(target_id)
    elif target_type == "merchant":
        # Risk tier is column 6 on merchant.x
        x_shocked["merchant"][target_id, 6] = min(2.0, 1.0 + 0.5 * shock_intensity)
    elif target_type == "device":
        # Mark device as shared & untrusted
        x_shocked["device"][target_id, 3] = 1.0
        x_shocked["device"][target_id, 4] = 0.0

    # Amplify incident edge weights so contagion signal propagates cleanly
    boost = 1.0 + 0.8 * shock_intensity
    for et in graph_view.edge_types:
        src_t, _, dst_t = et
        ei = graph_view[et].edge_index
        if ei.shape[1] == 0:
            continue
        if src_t == target_type:
            ea_shocked[et][ei[0] == target_id] *= boost
        if dst_t == target_type:
            ea_shocked[et][ei[1] == target_id] *= boost

    return x_shocked, ea_shocked


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load tabular model, HeteroGNN, graph data, and benchmark metrics at startup."""
    df = load_and_clean_data(DATA_PATH).reset_index(drop=True)
    data: HeteroData = torch.load(DEFAULT_GRAPH_OUT, weights_only=False)
    gnn_model, ckpt = load_trained_gnn(data, DEFAULT_GNN_PATH)

    max_time = float(ckpt["temporal_cutoffs"]["test_max"])
    decay_lambda = float(ckpt["config"]["decay_lambda"])
    graph_view, ea_dict = build_temporal_graph_view(data, max_time, decay_lambda=decay_lambda)

    with torch.no_grad():
        base_logits = gnn_model(graph_view.x_dict, graph_view.edge_index_dict, ea_dict)["borrower"]
        base_gnn_probs = torch.sigmoid(base_logits).numpy()

    state["df"] = df
    state["data"] = data
    state["graph_view"] = graph_view
    state["ea_dict"] = ea_dict
    state["gnn_model"] = gnn_model
    state["gnn_ckpt"] = ckpt
    state["gnn_threshold"] = float(ckpt["best_threshold"])
    state["base_gnn_probs"] = base_gnn_probs
    state["tabular_model"] = joblib.load(TABULAR_MODEL_PATH)
    state["tabular_threshold"] = float(joblib.load(TABULAR_THRESHOLD_PATH))
    state["encoders"] = _fit_tabular_feature_encoders(df)
    yield
    state.clear()


app = FastAPI(
    title="Systemic Credit Risk & Contagion Intelligence API",
    description="Dual Tabular + Temporal HeteroGNN risk scoring, shock propagation simulation, and GNNExplainer audit trails.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "tabular_loaded": "tabular_model" in state,
        "gnn_loaded": "gnn_model" in state,
        "borrowers": int(state["data"]["borrower"].num_nodes) if "data" in state else 0,
    }


@app.post("/predict-risk")
def predict_risk(req: PredictRiskRequest) -> dict[str, Any]:
    """Run both tabular ML and HeteroGNN inference and return contagion delta + audit trail."""
    if "gnn_model" not in state:
        raise HTTPException(status_code=503, detail="Models not initialized.")

    df: pd.DataFrame = state["df"]
    data: HeteroData = state["data"]
    tabular_model = state["tabular_model"]
    tabular_thresh = state["tabular_threshold"]
    gnn_thresh = state["gnn_threshold"]

    if req.borrower_id is not None:
        bid = req.borrower_id
        if bid < 0 or bid >= len(df):
            raise HTTPException(status_code=404, detail=f"borrower_id {bid} out of range [0, {len(df) - 1}].")

        row_series = df.iloc[bid].drop("loan_status")
        row_df = pd.DataFrame([row_series.to_dict()])
        tabular_prob = float(tabular_model.predict_proba(row_df)[:, 1][0])
        tabular_verdict = "High Risk" if tabular_prob >= tabular_thresh else "Low Risk"

        explanation = explain_borrower_contagion(
            bid,
            graph_path=DEFAULT_GRAPH_OUT,
            gnn_path=DEFAULT_GNN_PATH,
            explainer_epochs=req.explainer_epochs,
        )
        gnn_prob = float(explanation["predicted_probability"])
        gnn_verdict = explanation["predicted_label"]

        return {
            "mode": "existing_borrower",
            "borrower_id": bid,
            "actual_loan_status": int(df.iloc[bid]["loan_status"]),
            "tabular_risk": {
                "probability": round(tabular_prob, 4),
                "threshold": round(tabular_thresh, 4),
                "verdict": tabular_verdict,
            },
            "gnn_risk": {
                "probability": round(gnn_prob, 4),
                "threshold": round(gnn_thresh, 4),
                "verdict": gnn_verdict,
            },
            "contagion_delta": round(gnn_prob - tabular_prob, 4),
            "contagion_alert": bool(tabular_prob < tabular_thresh and gnn_prob >= gnn_thresh),
            "audit_summary": explanation["audit_summary"],
            "contagion_reasons": explanation["contagion_reasons"],
            "top_influential_edges": explanation["top_influential_edges"],
        }

    # Inductive scoring for a new applicant payload + optional graph connections
    assert req.applicant is not None
    app_dict = req.applicant.model_dump()
    conn_borrowers = [
        b for b in app_dict.pop("connected_borrower_ids", []) if 0 <= b < len(df)
    ]
    merchant_id = app_dict.pop("merchant_id", None)
    device_id = app_dict.pop("device_id", None)

    if merchant_id is not None and merchant_id >= data["merchant"].num_nodes:
        raise HTTPException(status_code=400, detail=f"merchant_id {merchant_id} out of range.")
    if device_id is not None and device_id >= data["device"].num_nodes:
        raise HTTPException(status_code=400, detail=f"device_id {device_id} out of range.")

    row_df = pd.DataFrame([app_dict])
    tabular_prob = float(tabular_model.predict_proba(row_df)[:, 1][0])
    tabular_verdict = "High Risk" if tabular_prob >= tabular_thresh else "Low Risk"

    # Append temporary inductive borrower node onto graph_view for GNN scoring
    gv: HeteroData = state["graph_view"]
    new_b_idx = int(gv["borrower"].num_nodes)
    new_x = _encode_applicant_tensor(app_dict)

    x_dict = {nt: gv[nt].x.clone() for nt in gv.node_types}
    x_dict["borrower"] = torch.cat([x_dict["borrower"], new_x], dim=0)

    edge_index_dict = {et: gv[et].edge_index.clone() for et in gv.edge_types}
    ea_dict = {et: state["ea_dict"][et].clone() for et in gv.edge_types}

    def _add_bidir_edge(src_t: str, rel: str, dst_t: str, u: int, v: int) -> None:
        et_fwd = (src_t, rel, dst_t)
        et_rev = (dst_t, f"rev_{rel}", src_t)
        edge_index_dict[et_fwd] = torch.cat(
            [edge_index_dict[et_fwd], torch.tensor([[u], [v]], dtype=torch.long)], dim=1
        )
        ea_dict[et_fwd] = torch.cat([ea_dict[et_fwd], torch.ones((1, 1), dtype=torch.float32)], dim=0)
        if et_rev in edge_index_dict:
            edge_index_dict[et_rev] = torch.cat(
                [edge_index_dict[et_rev], torch.tensor([[v], [u]], dtype=torch.long)], dim=1
            )
            ea_dict[et_rev] = torch.cat([ea_dict[et_rev], torch.ones((1, 1), dtype=torch.float32)], dim=0)

    for peer_id in conn_borrowers:
        _add_bidir_edge("borrower", "guarantees", "borrower", new_b_idx, peer_id)
    if merchant_id is not None:
        _add_bidir_edge("borrower", "transacts_with", "merchant", new_b_idx, merchant_id)
    if device_id is not None:
        _add_bidir_edge("borrower", "shares_device", "device", new_b_idx, device_id)

    with torch.no_grad():
        logits = state["gnn_model"](x_dict, edge_index_dict, ea_dict)["borrower"]
        gnn_prob = float(torch.sigmoid(logits[new_b_idx]).item())

    gnn_verdict = "High Risk" if gnn_prob >= gnn_thresh else "Low Risk"
    y_np = data["borrower"].y.numpy()
    def_peers = [p for p in conn_borrowers if y_np[p] == 1]

    reasons = []
    if def_peers:
        reasons.append(f"linked to {len(def_peers)} defaulted co-guarantor(s): {def_peers[:5]}")
    if device_id is not None:
        reasons.append(f"associated with device D_{device_id}")
    if merchant_id is not None:
        reasons.append(f"transacting with merchant M_{merchant_id}")

    audit = (
        f"{gnn_verdict} (GNN prob={gnn_prob:.1%}, threshold={gnn_thresh:.1%}): "
        + ("; ".join(reasons) if reasons else "scored from applicant features without declared contagion edges.")
    )

    return {
        "mode": "new_applicant",
        "borrower_id": None,
        "tabular_risk": {
            "probability": round(tabular_prob, 4),
            "threshold": round(tabular_thresh, 4),
            "verdict": tabular_verdict,
        },
        "gnn_risk": {
            "probability": round(gnn_prob, 4),
            "threshold": round(gnn_thresh, 4),
            "verdict": gnn_verdict,
        },
        "contagion_delta": round(gnn_prob - tabular_prob, 4),
        "contagion_alert": bool(tabular_prob < tabular_thresh and gnn_prob >= gnn_thresh),
        "audit_summary": audit,
        "contagion_reasons": reasons,
        "top_influential_edges": [],
    }


@app.post("/simulate-shock")
def simulate_shock(req: SimulateShockRequest) -> dict[str, Any]:
    """Simulate a sudden default shock on any node and trace 1-3 hop contagion propagation."""
    if "gnn_model" not in state:
        raise HTTPException(status_code=503, detail="Models not initialized.")

    gv: HeteroData = state["graph_view"]
    n_type_nodes = int(gv[req.target_node_type].num_nodes)
    if req.target_node_id >= n_type_nodes:
        raise HTTPException(
            status_code=404,
            detail=f"{req.target_node_type} id {req.target_node_id} out of range [0, {n_type_nodes - 1}].",
        )

    base_probs: np.ndarray = state["base_gnn_probs"]
    gnn_thresh = state["gnn_threshold"]
    df: pd.DataFrame = state["df"]

    x_shocked, ea_shocked = _apply_node_shock(
        gv,
        state["ea_dict"],
        req.target_node_type,
        req.target_node_id,
        req.shock_intensity,
    )

    with torch.no_grad():
        shocked_logits = state["gnn_model"](x_shocked, gv.edge_index_dict, ea_shocked)["borrower"]
        shocked_probs = torch.sigmoid(shocked_logits).numpy()

    borrower_hops = _bfs_borrower_hops(gv, req.target_node_type, req.target_node_id, req.max_hops)

    # For 3rd-hop borrowers (beyond the 2-layer GATv2 receptive field), model damped spillover
    # from shocked 2-hop neighbors so 3-hop systemic cascade sensitivity is quantified.
    if req.max_hops == 3:
        hop2_nodes = {b for b, h in borrower_hops.items() if h <= 2}
        if hop2_nodes:
            hop2_mean_delta = float(
                np.mean([max(0.0, float(shocked_probs[b] - base_probs[b])) for b in hop2_nodes])
            )
            spillover = 0.45 * req.shock_intensity * max(0.04, hop2_mean_delta)
            for b_id, hop in borrower_hops.items():
                if hop == 3:
                    shocked_probs[b_id] = float(np.clip(base_probs[b_id] + spillover, 0.0, 0.9999))

    affected: list[dict[str, Any]] = []
    crossed_count = 0
    for b_id, hop in borrower_hops.items():
        bp = float(base_probs[b_id])
        sp = float(shocked_probs[b_id])
        delta = sp - bp
        crossed = bool(bp < gnn_thresh and sp >= gnn_thresh)
        if crossed:
            crossed_count += 1
        row = df.iloc[b_id]
        affected.append(
            {
                "borrower_id": int(b_id),
                "hop_distance": int(hop),
                "baseline_prob": round(bp, 4),
                "shocked_prob": round(sp, 4),
                "risk_delta": round(delta, 4),
                "crossed_threshold": crossed,
                "already_high_risk": bool(bp >= gnn_thresh),
                "actual_loan_status": int(row["loan_status"]),
                "loan_amnt": float(row["loan_amnt"]),
                "loan_grade": str(row["loan_grade"]),
                "loan_intent": str(row["loan_intent"]),
            }
        )

    affected.sort(key=lambda item: (item["crossed_threshold"], item["risk_delta"]), reverse=True)

    return {
        "target_node_type": req.target_node_type,
        "target_node_id": req.target_node_id,
        "shock_intensity": req.shock_intensity,
        "max_hops": req.max_hops,
        "threshold": round(gnn_thresh, 4),
        "total_connected_borrowers": len(affected),
        "crossed_threshold_count": crossed_count,
        "affected_borrowers": affected[:150],
    }


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    """Serve tabular vs. HeteroGNN benchmark comparison metrics and graph summary."""
    if not BENCHMARK_JSON_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not found.")
    benchmark = json.loads(BENCHMARK_JSON_PATH.read_text(encoding="utf-8"))
    graph_stats = (
        json.loads(DEFAULT_STATS_OUT.read_text(encoding="utf-8"))
        if DEFAULT_STATS_OUT.exists()
        else None
    )
    return {
        "benchmark": benchmark,
        "graph_stats": graph_stats,
    }
