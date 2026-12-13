"""Sanity-check & topological summary report for the Credit Risk Heterogeneous Graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.graph_builder import DEFAULT_GRAPH_OUT, build_hetero_graph, compute_graph_stats


def print_graph_summary(graph_path: Path = DEFAULT_GRAPH_OUT) -> None:
    """Load saved HeteroData (or build if missing) and print formatted sanity-check stats."""
    if graph_path.exists():
        data = torch.load(graph_path, weights_only=False)
    else:
        data, _, _ = build_hetero_graph()

    stats = compute_graph_stats(data)

    print("=" * 68)
    print("HETEROGENEOUS CREDIT RISK & CONTAGION GRAPH SUMMARY")
    print("=" * 68)
    print(f"Total Nodes : {stats['total_nodes']:,}")
    for nt, count in stats["node_counts"].items():
        dim = stats["node_feature_dims"][nt]
        print(f"  - {nt:<10s}: {count:>7,d} nodes (feature dim = {dim})")

    print(f"\nTotal Primary Edges : {stats['total_primary_edges']:,} "
          f"(with reverse edges: {stats['total_edges_with_reverse']:,})")
    for et_key, info in stats["edge_stats"].items():
        sd = info["src_degree"]
        print(
            f"  - {et_key:<42s}: {info['count']:>6,d} edges | "
            f"src deg mean={sd['mean']:.2f}, p95={sd['p95']:.1f}, max={sd['max']:.0f} | "
            f"t=[{info['time_min']:.1f}, {info['time_max']:.1f}]"
        )

    proj = stats["contagion_projection"]
    pd_stats = proj["degree_summary"]
    print("\nBorrower Contagion Network (Guarantees + Shared Devices + B2B Transfers):")
    print(f"  - Contagion projection edges       : {proj['edges']:,}")
    print(f"  - Shared device hubs               : {stats['shared_device_hubs']:,}")
    print(f"  - Degree distribution (borrowers)  : min={pd_stats['min']:.0f}, median={pd_stats['median']:.1f}, "
          f"mean={pd_stats['mean']:.2f}, p95={pd_stats['p95']:.1f}, max={pd_stats['max']:.0f}")
    print(f"  - Connected components (total)     : {proj['connected_components']:,}")
    print(f"  - Non-trivial clusters (size >= 2) : {proj['non_trivial_clusters_size_ge_2']:,}")
    print(f"  - Largest connected cluster        : {proj['largest_cluster_size']:,} borrowers")
    print(f"  - Default clusters (>=2 defaulters): {proj['default_enriched_clusters_ge_2_defaulters']:,}")
    print(f"  - High-risk clusters (>=50% def.)  : {proj['high_risk_clusters_ge_50pct_default']:,}")
    print(f"  - Baseline default rate            : {stats['borrower_default_rate']:.2%}")
    print(f"  - Default-default edge rate        : {proj['default_edge_homophily']:.2%}")
    print(f"  - Conditional contagion rate       : {proj['conditional_contagion_rate']:.2%}")

    ts = stats["temporal_splits"]
    print(f"\nTemporal Splits -> train: {ts['train_nodes']:,} | val: {ts['val_nodes']:,} | test: {ts['test_nodes']:,}")
    print("=" * 68)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Print sanity-check summary for the credit risk graph.")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH_OUT, help="Path to saved HeteroData .pt")
    args = parser.parse_args()
    print_graph_summary(args.graph)
