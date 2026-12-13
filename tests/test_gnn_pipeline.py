"""Integration tests for Temporal HeteroGNN, Benchmark, and GNNExplainer modules."""

import numpy as np
import torch

from src.evaluate_benchmark import recall_at_fpr
from src.explainer import explain_borrower_contagion
from src.gnn_model import DEFAULT_GNN_PATH, build_temporal_graph_view, load_trained_gnn
from src.graph_builder import DEFAULT_GRAPH_OUT


def test_temporal_graph_view_enforces_cutoff() -> None:
    data = torch.load(DEFAULT_GRAPH_OUT, weights_only=False)
    cutoff = 150.0
    filtered, edge_attr = build_temporal_graph_view(data, max_time=cutoff)

    for et in filtered.edge_types:
        et_time = filtered[et].edge_time
        assert (et_time <= cutoff).all()
        assert edge_attr[et].shape == (filtered[et].edge_index.shape[1], 1)
        assert (edge_attr[et] > 0.0).all()
        assert (edge_attr[et] <= 1.0).all()


def test_recall_at_fpr_metric() -> None:
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    y_prob = np.array(
        [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.85,
         0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 0.92, 0.95]
    )
    r5 = recall_at_fpr(y_true, y_prob, max_fpr=0.05)
    assert 0.0 <= r5 <= 1.0


def test_saved_gnn_and_explainer_end_to_end() -> None:
    if not DEFAULT_GNN_PATH.exists():
        return
    data = torch.load(DEFAULT_GRAPH_OUT, weights_only=False)
    model, ckpt = load_trained_gnn(data, DEFAULT_GNN_PATH)
    assert model is not None
    assert 0.0 < ckpt["best_threshold"] < 1.0

    # Pick a high-risk borrower from the test window
    test_ids = torch.where(data["borrower"].test_mask & (data["borrower"].y == 1))[0]
    target_id = int(test_ids[0].item())
    explanation = explain_borrower_contagion(target_id, explainer_epochs=15, top_k=5)

    assert explanation["borrower_id"] == target_id
    assert 0.0 <= explanation["predicted_probability"] <= 1.0
    assert len(explanation["top_influential_edges"]) > 0
    assert "audit_summary" in explanation and len(explanation["audit_summary"]) > 20
