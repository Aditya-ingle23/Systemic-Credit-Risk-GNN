"""Contagion path explainability for Temporal HeteroGNN using PyTorch Geometric GNNExplainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.explain import Explainer, GNNExplainer

from src.gnn_model import DEFAULT_GNN_PATH, build_temporal_graph_view, load_trained_gnn
from src.graph_builder import DEFAULT_GRAPH_OUT, INTENT_CATEGORIES

BASE_DIR = Path(__file__).resolve().parent.parent
CONTAGION_CSV = BASE_DIR / "reports" / "contagion_cases.csv"

NODE_PREFIX = {
    "borrower": "B",
    "merchant": "M",
    "device": "D",
    "account": "A",
}


class BorrowerExplainerWrapper(nn.Module):
    """Adapts ``to_hetero`` dict output to a single borrower logit tensor for PyG ``Explainer``."""

    def __init__(self, hetero_model: nn.Module) -> None:
        super().__init__()
        self.hetero_model = hetero_model

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> torch.Tensor:
        return self.hetero_model(x_dict, edge_index_dict, edge_attr_dict)["borrower"]


def _format_node_tag(node_type: str, global_id: int) -> str:
    return f"{NODE_PREFIX.get(node_type, node_type[0].upper())}_{global_id}"


def _extract_2hop_ego_subgraph(
    data: HeteroData,
    edge_attr_dict: dict[tuple[str, str, str], torch.Tensor],
    borrower_id: int,
    max_neighbors_per_type: int = 80,
) -> tuple[HeteroData, dict[tuple[str, str, str], torch.Tensor], dict[str, list[int]], int]:
    """Extract a compact 2-hop heterogeneous ego subgraph around ``borrower_id``."""
    selected: dict[str, set[int]] = {nt: set() for nt in data.node_types}
    selected["borrower"].add(borrower_id)

    # Hop 1: all nodes adjacent to target borrower
    hop1_added: dict[str, set[int]] = {nt: set() for nt in data.node_types}
    for src_t, rel, dst_t in data.edge_types:
        ei = data[src_t, rel, dst_t].edge_index
        if src_t == "borrower":
            mask = ei[0] == borrower_id
            for dst in ei[1, mask].tolist():
                hop1_added[dst_t].add(int(dst))
        if dst_t == "borrower":
            mask = ei[1] == borrower_id
            for src in ei[0, mask].tolist():
                hop1_added[src_t].add(int(src))

    for nt, ids in hop1_added.items():
        selected[nt].update(sorted(ids)[:max_neighbors_per_type])

    # Hop 2: expand from hop-1 nodes (prioritizing connections to defaulted borrowers)
    y_np = data["borrower"].y.numpy()
    hop2_candidates: dict[str, list[int]] = {nt: [] for nt in data.node_types}
    for src_t, rel, dst_t in data.edge_types:
        if not selected[src_t]:
            continue
        ei = data[src_t, rel, dst_t].edge_index
        src_tensor = torch.tensor(sorted(selected[src_t]), dtype=torch.long)
        mask = torch.isin(ei[0], src_tensor)
        dsts = ei[1, mask].tolist()
        if dst_t == "borrower":
            # Prioritize defaulted peers first for sharper contagion explanations
            dsts = sorted(set(int(d) for d in dsts), key=lambda d: (y_np[d] == 0, d))
        else:
            dsts = sorted(set(int(d) for d in dsts))
        hop2_candidates[dst_t].extend(dsts)

    for nt, cands in hop2_candidates.items():
        for cid in cands:
            if len(selected[nt]) >= max_neighbors_per_type:
                break
            selected[nt].add(cid)

    # Build local->global and global->local maps.
    # Append 1 isolated dummy node per node type so any empty edge type in the 2-hop ego
    # subgraph can safely hold 1 disconnected dummy edge (required by PyG GNNExplainer._initialize_masks).
    local_to_global: dict[str, list[int]] = {}
    global_to_local: dict[str, dict[int, int]] = {}
    dummy_local_idx: dict[str, int] = {}
    sub = HeteroData()

    for nt in data.node_types:
        g_ids = sorted(selected[nt])
        local_to_global[nt] = g_ids
        global_to_local[nt] = {gid: lid for lid, gid in enumerate(g_ids)}
        dummy_local_idx[nt] = len(g_ids)
        dummy_row = torch.zeros((1, data[nt].x.shape[1]), dtype=data[nt].x.dtype)

        if not g_ids:
            sub[nt].x = dummy_row
            continue

        idx_t = torch.tensor(g_ids, dtype=torch.long)
        sub[nt].x = torch.cat([data[nt].x[idx_t], dummy_row], dim=0)
        if nt == "borrower":
            dummy_y = torch.zeros((1,), dtype=data[nt].y.dtype)
            sub[nt].y = torch.cat([data[nt].y[idx_t], dummy_y], dim=0)

    sub_ea: dict[tuple[str, str, str], torch.Tensor] = {}
    for et in data.edge_types:
        src_t, _, dst_t = et
        g2l_src = global_to_local[src_t]
        g2l_dst = global_to_local[dst_t]
        ei = data[et].edge_index
        ea = edge_attr_dict[et]
        etime = data[et].edge_time

        kept_ei = torch.empty((2, 0), dtype=torch.long)
        kept_mask = None
        if g2l_src and g2l_dst and ei.shape[1] > 0:
            src_allowed = torch.tensor(list(g2l_src.keys()), dtype=torch.long)
            dst_allowed = torch.tensor(list(g2l_dst.keys()), dtype=torch.long)
            kept_mask = torch.isin(ei[0], src_allowed) & torch.isin(ei[1], dst_allowed)
            kept_ei = ei[:, kept_mask]

        if kept_ei.shape[1] == 0:
            sub[et].edge_index = torch.tensor(
                [[dummy_local_idx[src_t]], [dummy_local_idx[dst_t]]], dtype=torch.long
            )
            sub[et].edge_time = torch.zeros((1,), dtype=torch.float32)
            sub_ea[et] = torch.zeros((1, 1), dtype=torch.float32)
            continue

        mapped_src = torch.tensor([g2l_src[int(u)] for u in kept_ei[0].tolist()], dtype=torch.long)
        mapped_dst = torch.tensor([g2l_dst[int(v)] for v in kept_ei[1].tolist()], dtype=torch.long)
        sub[et].edge_index = torch.stack([mapped_src, mapped_dst], dim=0)
        sub[et].edge_time = etime[kept_mask]
        sub_ea[et] = ea[kept_mask]

    target_local_idx = global_to_local["borrower"][borrower_id]
    return sub, sub_ea, local_to_global, target_local_idx


def _describe_merchant_sector(data: HeteroData, merchant_id: int) -> str:
    mx = data["merchant"].x[merchant_id][: len(INTENT_CATEGORIES)]
    sector_idx = int(torch.argmax(mx).item())
    return INTENT_CATEGORIES[sector_idx]


def explain_borrower_contagion(
    borrower_id: int,
    graph_path: Path = DEFAULT_GRAPH_OUT,
    gnn_path: Path = DEFAULT_GNN_PATH,
    explainer_epochs: int = 60,
    top_k: int = 6,
) -> dict[str, Any]:
    """Run ``GNNExplainer`` on a borrower's 2-hop neighborhood and return contagion audit paths."""
    data: HeteroData = torch.load(graph_path, weights_only=False)
    if borrower_id < 0 or borrower_id >= data["borrower"].num_nodes:
        raise ValueError(f"borrower_id {borrower_id} out of range [0, {data['borrower'].num_nodes - 1}].")

    gnn_model, ckpt = load_trained_gnn(data, gnn_path)
    threshold = float(ckpt["best_threshold"])
    decay_lambda = float(ckpt["config"]["decay_lambda"])
    max_time = float(ckpt["temporal_cutoffs"]["test_max"])

    full_view, full_ea = build_temporal_graph_view(data, max_time, decay_lambda=decay_lambda)

    # Full-graph prediction for exact consistency with benchmark
    with torch.no_grad():
        full_logits = gnn_model(full_view.x_dict, full_view.edge_index_dict, full_ea)["borrower"]
        pred_prob = float(torch.sigmoid(full_logits[borrower_id]).item())

    pred_label = "High Risk" if pred_prob >= threshold else "Low Risk"
    actual_label = int(data["borrower"].y[borrower_id].item())

    # Local 2-hop ego subgraph for fast GNNExplainer execution
    sub, sub_ea, l2g, target_local = _extract_2hop_ego_subgraph(full_view, full_ea, borrower_id)

    wrapper = BorrowerExplainerWrapper(gnn_model)
    explainer = Explainer(
        model=wrapper,
        algorithm=GNNExplainer(epochs=explainer_epochs),
        explanation_type="model",
        node_mask_type="object",
        edge_mask_type="object",
        model_config=dict(mode="binary_classification", task_level="node", return_type="raw"),
    )

    explanation = explainer(
        sub.x_dict,
        sub.edge_index_dict,
        index=torch.tensor([target_local], dtype=torch.long),
        edge_attr_dict=sub_ea,
    )

    y_global = data["borrower"].y.numpy()
    edge_mask_dict = explanation.edge_mask_dict
    influential_edges: list[dict[str, Any]] = []

    for et, mask_tensor in edge_mask_dict.items():
        src_t, rel, dst_t = et
        ei = sub[et].edge_index
        etime = sub[et].edge_time
        if ei.shape[1] == 0:
            continue

        scores = mask_tensor.detach().cpu().numpy()
        for e_i in range(ei.shape[1]):
            u_local = int(ei[0, e_i].item())
            v_local = int(ei[1, e_i].item())
            if u_local >= len(l2g[src_t]) or v_local >= len(l2g[dst_t]):
                continue
            u_global = l2g[src_t][u_local]
            v_global = l2g[dst_t][v_local]

            # Normalize direction into clean display relation
            clean_rel = rel[4:] if rel.startswith("rev_") else rel
            if rel.startswith("rev_"):
                src_type_disp, src_id_disp = dst_t, v_global
                dst_type_disp, dst_id_disp = src_t, u_global
            else:
                src_type_disp, src_id_disp = src_t, u_global
                dst_type_disp, dst_id_disp = dst_t, v_global

            src_tag = _format_node_tag(src_type_disp, src_id_disp)
            dst_tag = _format_node_tag(dst_type_disp, dst_id_disp)

            # Identify whether the neighbor endpoint is defaulted (or links to a defaulted account)
            neighbor_defaulted = False
            if src_type_disp in ("borrower", "account") and src_id_disp != borrower_id:
                neighbor_defaulted = bool(y_global[src_id_disp] == 1)
            if dst_type_disp in ("borrower", "account") and dst_id_disp != borrower_id:
                neighbor_defaulted = neighbor_defaulted or bool(y_global[dst_id_disp] == 1)

            influential_edges.append(
                {
                    "edge_type": clean_rel,
                    "source": src_tag,
                    "target": dst_tag,
                    "importance": round(float(scores[e_i]), 4),
                    "edge_time_day": round(float(etime[e_i].item()), 1),
                    "involves_defaulted_peer": neighbor_defaulted,
                }
            )

    # Deduplicate symmetric reverse/forward pairs by keeping the max importance
    dedup_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in influential_edges:
        key = (item["edge_type"], item["source"], item["target"])
        if key not in dedup_map or item["importance"] > dedup_map[key]["importance"]:
            dedup_map[key] = item

    sorted_edges = sorted(dedup_map.values(), key=lambda x: x["importance"], reverse=True)[:top_k]

    # Trace specific 1-hop & 2-hop contagion paths for plain-English audit summary
    audit_reasons: list[str] = []

    # Check shared devices -> defaulted co-users
    dev_ei = full_view["borrower", "shares_device", "device"].edge_index
    rev_dev_ei = full_view["device", "rev_shares_device", "borrower"].edge_index
    my_devs = dev_ei[1, dev_ei[0] == borrower_id].tolist()
    for d_id in my_devs:
        peers = [int(p) for p in rev_dev_ei[1, rev_dev_ei[0] == d_id].tolist() if int(p) != borrower_id]
        def_peers = [p for p in peers if y_global[p] == 1]
        if def_peers:
            peer_tags = ", ".join(_format_node_tag("borrower", p) for p in def_peers[:3])
            audit_reasons.append(
                f"shared device D_{d_id} linked to {len(def_peers)} defaulted borrower(s) ({peer_tags})"
            )

    # Check co-guarantor default links
    guar_peers: list[int] = []
    for et in [("borrower", "guarantees", "borrower"), ("borrower", "rev_guarantees", "borrower")]:
        ei = full_view[et].edge_index
        guar_peers.extend(int(x) for x in ei[1, ei[0] == borrower_id].tolist() if int(x) != borrower_id)
    def_guar = sorted({p for p in guar_peers if y_global[p] == 1})
    if def_guar:
        tags = ", ".join(_format_node_tag("borrower", p) for p in def_guar[:3])
        audit_reasons.append(f"co-guarantor exposure to defaulted borrower(s) ({tags})")

    # Check B2B account transfer default links
    b2b_peers: list[int] = []
    for et in [("account", "transfers_to", "account"), ("account", "rev_transfers_to", "account")]:
        ei = full_view[et].edge_index
        b2b_peers.extend(int(x) for x in ei[1, ei[0] == borrower_id].tolist() if int(x) != borrower_id)
    def_b2b = sorted({p for p in b2b_peers if y_global[p] == 1})
    if def_b2b:
        tags = ", ".join(_format_node_tag("account", p) for p in def_b2b[:3])
        audit_reasons.append(f"B2B cash-flow transfer exposure to defaulted account(s) ({tags})")

    # Check merchant 2-hop default hubs
    tx_ei = full_view["borrower", "transacts_with", "merchant"].edge_index
    rev_tx_ei = full_view["merchant", "rev_transacts_with", "borrower"].edge_index
    my_merchants = tx_ei[1, tx_ei[0] == borrower_id].tolist()
    for m_id in my_merchants:
        m_customers = [int(c) for c in rev_tx_ei[1, rev_tx_ei[0] == m_id].tolist() if int(c) != borrower_id]
        m_defaults = sum(1 for c in m_customers if y_global[c] == 1)
        if m_customers and (m_defaults / len(m_customers)) >= 0.30 and m_defaults >= 5:
            sector = _describe_merchant_sector(data, int(m_id))
            audit_reasons.append(
                f"2-hop exposure to high-default merchant M_{m_id} ({sector}, "
                f"{m_defaults}/{len(m_customers)} peers defaulted)"
            )

    if audit_reasons:
        reason_text = "; ".join(audit_reasons)
    elif sorted_edges:
        top_e = sorted_edges[0]
        reason_text = f"primary structural signal via {top_e['edge_type']} ({top_e['source']} -> {top_e['target']})"
    else:
        reason_text = "individual borrower financial features without active neighbor contagion"

    audit_summary = (
        f"{pred_label} (GNN prob={pred_prob:.1%}, threshold={threshold:.1%}): "
        f"driven by {reason_text}."
    )

    return {
        "borrower_id": int(borrower_id),
        "predicted_probability": round(pred_prob, 4),
        "threshold": round(threshold, 4),
        "predicted_label": pred_label,
        "actual_loan_status": actual_label,
        "subgraph_node_counts": {nt: len(ids) for nt, ids in l2g.items()},
        "top_influential_edges": sorted_edges,
        "contagion_reasons": audit_reasons,
        "audit_summary": audit_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain borrower credit risk via GNNExplainer.")
    parser.add_argument("--borrower-id", type=int, default=None, help="Borrower node index to explain.")
    parser.add_argument("--epochs", type=int, default=60, help="GNNExplainer optimization epochs.")
    args = parser.parse_args()

    target_id = args.borrower_id
    if target_id is None:
        if CONTAGION_CSV.exists():
            cdf = pd.read_csv(CONTAGION_CSV)
            if not cdf.empty:
                target_id = int(cdf.iloc[0]["borrower_id"])
        if target_id is None:
            target_id = 0

    result = explain_borrower_contagion(target_id, explainer_epochs=args.epochs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
