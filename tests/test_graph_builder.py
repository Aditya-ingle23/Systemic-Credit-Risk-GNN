"""Tests for Heterogeneous Temporal Credit Risk Graph construction & sanity stats."""

import torch
from torch_geometric.data import HeteroData

from src.graph_builder import GraphConfig, build_hetero_graph, compute_graph_stats


def test_build_hetero_graph_structure_and_temporal_attrs() -> None:
    cfg = GraphConfig(seed=42, merchants_per_intent=30)
    data, df, metadata = build_hetero_graph(config=cfg)

    assert isinstance(data, HeteroData)
    assert set(data.node_types) == {"borrower", "merchant", "device", "account"}
    assert data["borrower"].num_nodes == len(df)
    assert data["borrower"].y.shape[0] == len(df)
    assert data["borrower"].x.dtype == torch.float32
    assert not torch.isnan(data["borrower"].x).any()

    # Check primary edge types and temporal attributes
    for et in metadata["primary_edge_types"]:
        assert et in data.edge_types
        store = data[et]
        assert store.edge_index.shape[0] == 2
        assert store.edge_index.shape[1] > 0
        assert store.edge_time.shape[0] == store.edge_index.shape[1]
        assert (store.edge_time >= 0.0).all()
        assert (store.edge_time <= cfg.max_days).all()

    # Check disjoint temporal split masks cover all borrowers
    tr = data["borrower"].train_mask
    va = data["borrower"].val_mask
    te = data["borrower"].test_mask
    assert int((tr & va).sum()) == 0
    assert int((tr & te).sum()) == 0
    assert int((va & te).sum()) == 0
    assert int((tr | va | te).sum()) == len(df)


def test_graph_stats_detects_default_clusters() -> None:
    data, _, _ = build_hetero_graph(config=GraphConfig(seed=42))
    stats = compute_graph_stats(data)

    assert stats["total_nodes"] > data["borrower"].num_nodes
    assert stats["total_primary_edges"] > 0
    assert stats["shared_device_hubs"] > 0
    proj = stats["contagion_projection"]
    assert proj["non_trivial_clusters_size_ge_2"] > 0
    assert proj["default_enriched_clusters_ge_2_defaulters"] > 0
