"""Heterogeneous temporal graph construction for Systemic Credit Risk & Contagion Detection.

Constructs a PyTorch Geometric ``HeteroData`` graph grounded in the cleaned
``credit_risk_dataset.csv`` borrower records, synthesizing relational structure
(merchants, shared devices, settlement accounts, co-guarantor links, and B2B
account transfers) with origination and interaction timestamps.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch_geometric.data import HeteroData

from train import CATEGORICAL_COLS, DATA_PATH, NUMERIC_COLS, load_and_clean_data

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GRAPH_OUT = BASE_DIR / "data" / "credit_risk_hetero_graph.pt"
DEFAULT_STATS_OUT = BASE_DIR / "data" / "graph_stats.json"

INTENT_CATEGORIES = [
    "DEBTCONSOLIDATION",
    "EDUCATION",
    "HOMEIMPROVEMENT",
    "MEDICAL",
    "PERSONAL",
    "VENTURE",
]
GRADE_RISK_MAP = {"A": 0.1, "B": 0.25, "C": 0.4, "D": 0.55, "E": 0.7, "F": 0.85, "G": 1.0}


@dataclass(frozen=True)
class GraphConfig:
    """Configuration for deterministic synthetic relational & temporal graph generation."""

    seed: int = 42
    merchants_per_intent: int = 60
    max_days: int = 365
    device_sharing_rate_low: float = 0.08
    device_sharing_rate_high: float = 0.42
    guarantor_edges_per_borrower: int = 1
    b2b_transfer_rate: float = 0.55
    add_reverse_edges: bool = True


def _build_borrower_features(df: pd.DataFrame) -> tuple[torch.Tensor, list[str]]:
    """Transform raw borrower columns into standardized feature tensors without label leakage."""
    num_imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    num_arr = scaler.fit_transform(num_imputer.fit_transform(df[NUMERIC_COLS]))

    cat_imputer = SimpleImputer(strategy="constant", fill_value="Missing")
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat_arr = ohe.fit_transform(cat_imputer.fit_transform(df[CATEGORICAL_COLS]))

    feature_names = [f"num__{c}" for c in NUMERIC_COLS] + [
        f"cat__{n}" for n in ohe.get_feature_names_out(CATEGORICAL_COLS)
    ]
    features = np.hstack([num_arr, cat_arr]).astype(np.float32)
    return torch.from_numpy(features), feature_names


def _generate_borrower_timestamps(df: pd.DataFrame, rng: np.random.Generator, max_days: int) -> np.ndarray:
    """Assign realistic origination days [0, max_days] with subtle systemic stress waves."""
    n = len(df)
    base_days = rng.uniform(0.0, float(max_days), size=n)

    # Anchor two systemic stress waves (around day ~110 and ~260) for risky cohorts
    is_stressed = (df["loan_status"].to_numpy() == 1) | (
        df["loan_grade"].isin(["E", "F", "G"]).to_numpy()
    )
    wave_mask = is_stressed & (rng.random(n) < 0.45)
    wave_centers = rng.choice([110.0, 260.0], size=int(wave_mask.sum()))
    base_days[wave_mask] = np.clip(
        wave_centers + rng.normal(0.0, 22.0, size=int(wave_mask.sum())),
        0.0,
        float(max_days),
    )
    return np.round(base_days, 2).astype(np.float32)


def _build_merchants(
    df: pd.DataFrame, rng: np.random.Generator, cfg: GraphConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame]:
    """Create merchant nodes and temporal borrower->transacts_with->merchant edges."""
    n_borrowers = len(df)
    n_intents = len(INTENT_CATEGORIES)
    n_merchants = n_intents * cfg.merchants_per_intent

    # Static merchant attributes: [intent_onehot (6), risk_tier, ticket_scale, capacity_norm]
    intent_onehot = np.zeros((n_merchants, n_intents), dtype=np.float32)
    merchant_intents = []
    for idx in range(n_intents):
        start = idx * cfg.merchants_per_intent
        end = (idx + 1) * cfg.merchants_per_intent
        intent_onehot[start:end, idx] = 1.0
        merchant_intents.extend([INTENT_CATEGORIES[idx]] * cfg.merchants_per_intent)

    risk_tier = rng.beta(2.0, 3.0, size=(n_merchants, 1)).astype(np.float32)
    ticket_scale = rng.normal(0.0, 1.0, size=(n_merchants, 1)).astype(np.float32)
    capacity_norm = rng.uniform(0.1, 1.0, size=(n_merchants, 1)).astype(np.float32)
    merchant_x = torch.from_numpy(
        np.hstack([intent_onehot, risk_tier, ticket_scale, capacity_norm])
    )

    merchant_meta = pd.DataFrame(
        {
            "merchant_id": np.arange(n_merchants),
            "intent": merchant_intents,
            "risk_tier": risk_tier.ravel(),
        }
    )

    # Map each borrower to 1-2 merchants within their loan_intent sector; higher risk borrowers
    # gravitate toward higher-risk merchants to capture sector contagion hubs.
    intent_to_ids = {
        intent: merchant_meta.index[merchant_meta["intent"] == intent].to_numpy()
        for intent in INTENT_CATEGORIES
    }
    intent_to_weights_high = {}
    intent_to_weights_low = {}
    for intent, mids in intent_to_ids.items():
        tiers = risk_tier[mids, 0]
        w_high = np.exp(3.0 * tiers)
        w_low = np.exp(-2.0 * tiers)
        intent_to_weights_high[intent] = w_high / w_high.sum()
        intent_to_weights_low[intent] = w_low / w_low.sum()

    src_list: list[int] = []
    dst_list: list[int] = []
    attr_list: list[list[float]] = []
    time_list: list[float] = []

    intents = df["loan_intent"].to_numpy()
    grades = df["loan_grade"].to_numpy()
    loan_amnts = df["loan_amnt"].to_numpy(dtype=np.float32)
    statuses = df["loan_status"].to_numpy()
    b_times = df["origination_day"].to_numpy(dtype=np.float32)

    amnt_mean = float(np.mean(loan_amnts))
    amnt_std = float(np.std(loan_amnts) + 1e-6)

    for b_idx in range(n_borrowers):
        intent = intents[b_idx]
        mids = intent_to_ids[intent]
        is_risky = statuses[b_idx] == 1 or GRADE_RISK_MAP.get(grades[b_idx], 0.3) >= 0.55
        probs = intent_to_weights_high[intent] if is_risky else intent_to_weights_low[intent]

        n_tx = 2 if rng.random() < 0.35 else 1
        chosen = rng.choice(mids, size=n_tx, replace=False, p=probs)
        norm_amnt = (float(loan_amnts[b_idx]) - amnt_mean) / amnt_std
        grade_val = GRADE_RISK_MAP.get(grades[b_idx], 0.3)

        for tx_i, m_idx in enumerate(chosen):
            tx_day = float(np.clip(b_times[b_idx] + rng.uniform(0.0, 14.0), 0.0, float(cfg.max_days)))
            src_list.append(b_idx)
            dst_list.append(int(m_idx))
            attr_list.append([norm_amnt / n_tx, float(tx_i + 1), grade_val])
            time_list.append(tx_day)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(attr_list, dtype=torch.float32)
    edge_time = torch.tensor(time_list, dtype=torch.float32)
    return merchant_x, edge_index, edge_attr, edge_time, merchant_meta


def _build_devices(
    df: pd.DataFrame, rng: np.random.Generator, cfg: GraphConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create device nodes and borrower->shares_device->device edges with fraud/default clusters."""
    n_borrowers = len(df)
    statuses = df["loan_status"].to_numpy()
    prior_default = (df["cb_person_default_on_file"] == "Y").to_numpy()
    b_times = df["origination_day"].to_numpy(dtype=np.float32)

    # Create a pool of shared devices (risk-biased) plus dedicated personal devices
    n_shared_risky = max(120, n_borrowers // 45)
    n_shared_normal = max(180, n_borrowers // 55)
    risky_pool = np.arange(0, n_shared_risky)
    normal_pool = np.arange(n_shared_risky, n_shared_risky + n_shared_normal)
    next_personal_id = n_shared_risky + n_shared_normal

    src_list: list[int] = []
    dst_list: list[int] = []
    attr_list: list[list[float]] = []
    time_list: list[float] = []

    for b_idx in range(n_borrowers):
        is_high_risk = (statuses[b_idx] == 1) or bool(prior_default[b_idx])
        share_prob = cfg.device_sharing_rate_high if is_high_risk else cfg.device_sharing_rate_low

        if rng.random() < share_prob:
            # Assign from shared pool (risky borrowers concentrate onto risky device clusters)
            if is_high_risk and rng.random() < 0.8:
                dev_id = int(rng.choice(risky_pool))
                trust_score = float(rng.uniform(0.05, 0.4))
            else:
                dev_id = int(rng.choice(normal_pool))
                trust_score = float(rng.uniform(0.4, 0.8))
        else:
            dev_id = next_personal_id
            next_personal_id += 1
            trust_score = float(rng.uniform(0.7, 0.99))

        login_freq = float(rng.uniform(0.2, 1.0))
        dev_time = float(np.clip(b_times[b_idx] - rng.uniform(0.0, 5.0), 0.0, float(cfg.max_days)))
        src_list.append(b_idx)
        dst_list.append(dev_id)
        attr_list.append([login_freq, trust_score])
        time_list.append(dev_time)

        # Secondary shared device link for ~10% of high-risk borrowers to bridge clusters
        if is_high_risk and rng.random() < 0.12:
            sec_dev = int(rng.choice(risky_pool))
            if sec_dev != dev_id:
                src_list.append(b_idx)
                dst_list.append(sec_dev)
                attr_list.append([float(rng.uniform(0.1, 0.6)), float(rng.uniform(0.05, 0.35))])
                time_list.append(float(np.clip(b_times[b_idx] + rng.uniform(1.0, 10.0), 0.0, float(cfg.max_days))))

    n_devices = next_personal_id
    # Static device features: [device_type_onehot (3), is_shared_flag, baseline_trust]
    dev_types = rng.integers(0, 3, size=n_devices)
    dev_type_oh = np.eye(3, dtype=np.float32)[dev_types]
    is_shared_pool = np.zeros((n_devices, 1), dtype=np.float32)
    is_shared_pool[: n_shared_risky + n_shared_normal, 0] = 1.0
    baseline_trust = np.full((n_devices, 1), 0.85, dtype=np.float32)
    baseline_trust[:n_shared_risky, 0] = rng.uniform(0.15, 0.45, size=n_shared_risky).astype(np.float32)
    baseline_trust[n_shared_risky : n_shared_risky + n_shared_normal, 0] = rng.uniform(
        0.5, 0.8, size=n_shared_normal
    ).astype(np.float32)

    device_x = torch.from_numpy(np.hstack([dev_type_oh, is_shared_pool, baseline_trust]))
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(attr_list, dtype=torch.float32)
    edge_time = torch.tensor(time_list, dtype=torch.float32)
    return device_x, edge_index, edge_attr, edge_time


def _build_guarantor_edges(
    df: pd.DataFrame, rng: np.random.Generator, cfg: GraphConfig
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesize temporal co-guarantor borrower->guarantees->borrower edges within risk/intent cohorts."""
    n_borrowers = len(df)
    statuses = df["loan_status"].to_numpy()
    intents = df["loan_intent"].to_numpy()
    grades = df["loan_grade"].to_numpy()
    b_times = df["origination_day"].to_numpy(dtype=np.float32)
    pct_inc = df["loan_percent_income"].to_numpy(dtype=np.float32)

    # Group borrowers into (intent, status_homophily_or_grade) buckets for realistic contagion links
    cohort_df = pd.DataFrame(
        {
            "idx": np.arange(n_borrowers),
            "intent": intents,
            "grade": grades,
            "status": statuses,
            "day": b_times,
        }
    )

    src_list: list[int] = []
    dst_list: list[int] = []
    attr_list: list[list[float]] = []
    time_list: list[float] = []

    # Build homophilic guarantee clusters (defaulters are ~70% likely to co-guarantee within
    # stressed cohorts, producing detectable contagion chains over time).
    by_intent_status = {
        key: grp["idx"].to_numpy()
        for key, grp in cohort_df.groupby(["intent", "status"], sort=False)
    }
    by_intent = {
        key: grp["idx"].to_numpy() for key, grp in cohort_df.groupby("intent", sort=False)
    }

    seen_pairs: set[tuple[int, int]] = set()
    for b_idx in range(n_borrowers):
        # ~45% of borrowers participate in a guarantor network
        if rng.random() > 0.45:
            continue

        intent = intents[b_idx]
        st = int(statuses[b_idx])
        same_status_pool = by_intent_status.get((intent, st), np.empty(0, dtype=int))
        any_status_pool = by_intent.get(intent, np.empty(0, dtype=int))

        use_same = len(same_status_pool) > 1 and rng.random() < (0.78 if st == 1 else 0.72)
        pool = same_status_pool if use_same else any_status_pool
        if len(pool) <= 1:
            continue

        partner = int(rng.choice(pool))
        if partner == b_idx:
            continue

        # Direct edge from earlier origination -> later origination to model forward temporal propagation
        if b_times[b_idx] <= b_times[partner]:
            src, dst = b_idx, partner
        else:
            src, dst = partner, b_idx

        if (src, dst) in seen_pairs:
            continue
        seen_pairs.add((src, dst))

        delta_t = float(max(0.0, b_times[dst] - b_times[src]))
        guarantee_ratio = float(np.clip(0.5 * (pct_inc[src] + pct_inc[dst]), 0.05, 1.0))
        strength = float(rng.uniform(0.4, 1.0))

        src_list.append(src)
        dst_list.append(dst)
        attr_list.append([guarantee_ratio, strength, delta_t / float(cfg.max_days)])
        time_list.append(float(b_times[dst]))

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(attr_list, dtype=torch.float32)
    edge_time = torch.tensor(time_list, dtype=torch.float32)
    return edge_index, edge_attr, edge_time


def _build_accounts_and_transfers(
    df: pd.DataFrame, rng: np.random.Generator, cfg: GraphConfig
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Create account nodes, borrower->owns->account edges, and temporal B2B account transfers."""
    n_borrowers = len(df)
    incomes = df["person_income"].to_numpy(dtype=np.float32)
    loan_amnts = df["loan_amnt"].to_numpy(dtype=np.float32)
    cred_hist = df["cb_person_cred_hist_length"].to_numpy(dtype=np.float32)
    pct_inc = df["loan_percent_income"].to_numpy(dtype=np.float32)
    intents = df["loan_intent"].to_numpy()
    statuses = df["loan_status"].to_numpy()
    b_times = df["origination_day"].to_numpy(dtype=np.float32)

    # One primary settlement account per borrower
    log_inc = np.log1p(incomes)
    log_inc_norm = (log_inc - log_inc.mean()) / (log_inc.std() + 1e-6)
    cred_norm = (cred_hist - cred_hist.mean()) / (cred_hist.std() + 1e-6)
    util_proxy = np.clip(pct_inc + rng.normal(0.0, 0.05, size=n_borrowers), 0.0, 1.0).astype(np.float32)
    is_business_acct = np.isin(intents, ["VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]).astype(np.float32)

    account_x = torch.from_numpy(
        np.column_stack([log_inc_norm, cred_norm, util_proxy, is_business_acct]).astype(np.float32)
    )

    # borrower -> owns -> account (1-to-1 primary settlement mapping)
    owns_src = torch.arange(n_borrowers, dtype=torch.long)
    owns_dst = torch.arange(n_borrowers, dtype=torch.long)
    owns_edge_index = torch.stack([owns_src, owns_dst], dim=0)
    owns_edge_attr = torch.from_numpy(
        np.column_stack([util_proxy, np.ones(n_borrowers, dtype=np.float32)]).astype(np.float32)
    )
    owns_edge_time = torch.from_numpy(b_times.copy())

    # B2B / P2P supplier-buyer transfers between accounts
    cohort_df = pd.DataFrame({"idx": np.arange(n_borrowers), "intent": intents, "status": statuses})
    by_intent_status = {
        key: grp["idx"].to_numpy() for key, grp in cohort_df.groupby(["intent", "status"], sort=False)
    }
    by_intent = {key: grp["idx"].to_numpy() for key, grp in cohort_df.groupby("intent", sort=False)}

    tr_src: list[int] = []
    tr_dst: list[int] = []
    tr_attr: list[list[float]] = []
    tr_time: list[float] = []

    amnt_mean = float(np.mean(loan_amnts))
    amnt_std = float(np.std(loan_amnts) + 1e-6)

    for src in range(n_borrowers):
        if rng.random() > cfg.b2b_transfer_rate:
            continue
        intent = intents[src]
        st = int(statuses[src])
        same_pool = by_intent_status.get((intent, st), np.empty(0, dtype=int))
        any_pool = by_intent.get(intent, np.empty(0, dtype=int))

        pool = same_pool if (len(same_pool) > 1 and rng.random() < 0.72) else any_pool
        if len(pool) <= 1:
            continue

        dst = int(rng.choice(pool))
        if dst == src:
            continue

        tx_time = float(np.clip(max(b_times[src], b_times[dst]) + rng.uniform(0.0, 20.0), 0.0, float(cfg.max_days)))
        tx_amnt_norm = ((float(loan_amnts[src]) * float(rng.uniform(0.1, 0.5))) - amnt_mean) / amnt_std
        tx_freq = float(rng.integers(1, 12)) / 12.0
        lag_norm = abs(float(b_times[dst] - b_times[src])) / float(cfg.max_days)

        tr_src.append(src)
        tr_dst.append(dst)
        tr_attr.append([tx_amnt_norm, tx_freq, lag_norm])
        tr_time.append(tx_time)

    transfer_edge_index = torch.tensor([tr_src, tr_dst], dtype=torch.long)
    transfer_edge_attr = torch.tensor(tr_attr, dtype=torch.float32)
    transfer_edge_time = torch.tensor(tr_time, dtype=torch.float32)

    return (
        account_x,
        owns_edge_index,
        owns_edge_attr,
        owns_edge_time,
        transfer_edge_index,
        transfer_edge_attr,
        transfer_edge_time,
    )


def build_hetero_graph(
    csv_path: Path = DATA_PATH,
    config: GraphConfig | None = None,
) -> tuple[HeteroData, pd.DataFrame, dict[str, Any]]:
    """Build a temporal PyG HeteroData graph from the credit risk dataset."""
    cfg = config or GraphConfig()
    rng = np.random.default_rng(cfg.seed)

    df = load_and_clean_data(csv_path).reset_index(drop=True)
    df["origination_day"] = _generate_borrower_timestamps(df, rng, cfg.max_days)

    borrower_x, borrower_feature_names = _build_borrower_features(df)
    borrower_y = torch.tensor(df["loan_status"].to_numpy(), dtype=torch.long)
    borrower_time = torch.tensor(df["origination_day"].to_numpy(), dtype=torch.float32)

    # Temporal split masks (70% earliest, 15% validation window, 15% latest test window)
    q70, q85 = np.quantile(df["origination_day"].to_numpy(), [0.70, 0.85])
    days = df["origination_day"].to_numpy()
    train_mask = torch.from_numpy(days <= q70)
    val_mask = torch.from_numpy((days > q70) & (days <= q85))
    test_mask = torch.from_numpy(days > q85)

    merchant_x, tx_ei, tx_ea, tx_et, _ = _build_merchants(df, rng, cfg)
    device_x, dev_ei, dev_ea, dev_et = _build_devices(df, rng, cfg)
    guar_ei, guar_ea, guar_et = _build_guarantor_edges(df, rng, cfg)
    (
        account_x,
        owns_ei,
        owns_ea,
        owns_et,
        tr_ei,
        tr_ea,
        tr_et,
    ) = _build_accounts_and_transfers(df, rng, cfg)

    data = HeteroData()

    # Nodes
    data["borrower"].x = borrower_x
    data["borrower"].y = borrower_y
    data["borrower"].timestamp = borrower_time
    data["borrower"].train_mask = train_mask
    data["borrower"].val_mask = val_mask
    data["borrower"].test_mask = test_mask

    data["merchant"].x = merchant_x
    data["device"].x = device_x
    data["account"].x = account_x

    # Primary temporal edges
    data["borrower", "transacts_with", "merchant"].edge_index = tx_ei
    data["borrower", "transacts_with", "merchant"].edge_attr = tx_ea
    data["borrower", "transacts_with", "merchant"].edge_time = tx_et

    data["borrower", "shares_device", "device"].edge_index = dev_ei
    data["borrower", "shares_device", "device"].edge_attr = dev_ea
    data["borrower", "shares_device", "device"].edge_time = dev_et

    data["borrower", "guarantees", "borrower"].edge_index = guar_ei
    data["borrower", "guarantees", "borrower"].edge_attr = guar_ea
    data["borrower", "guarantees", "borrower"].edge_time = guar_et

    data["borrower", "owns", "account"].edge_index = owns_ei
    data["borrower", "owns", "account"].edge_attr = owns_ea
    data["borrower", "owns", "account"].edge_time = owns_et

    data["account", "transfers_to", "account"].edge_index = tr_ei
    data["account", "transfers_to", "account"].edge_attr = tr_ea
    data["account", "transfers_to", "account"].edge_time = tr_et

    # Add explicit reverse edges for bidirectional HeteroConv / HGT message passing
    if cfg.add_reverse_edges:
        for src_t, rel, dst_t in [
            ("borrower", "transacts_with", "merchant"),
            ("borrower", "shares_device", "device"),
            ("borrower", "guarantees", "borrower"),
            ("borrower", "owns", "account"),
            ("account", "transfers_to", "account"),
        ]:
            ei = data[src_t, rel, dst_t].edge_index
            rev_rel = f"rev_{rel}"
            data[dst_t, rev_rel, src_t].edge_index = ei.flip(0)
            data[dst_t, rev_rel, src_t].edge_attr = data[src_t, rel, dst_t].edge_attr.clone()
            data[dst_t, rev_rel, src_t].edge_time = data[src_t, rel, dst_t].edge_time.clone()

    metadata = {
        "borrower_feature_names": borrower_feature_names,
        "temporal_split_days": {"train_max": float(q70), "val_max": float(q85), "max_day": float(cfg.max_days)},
        "primary_edge_types": [
            ("borrower", "transacts_with", "merchant"),
            ("borrower", "shares_device", "device"),
            ("borrower", "guarantees", "borrower"),
            ("borrower", "owns", "account"),
            ("account", "transfers_to", "account"),
        ],
    }
    return data, df, metadata


def _summarize_degree_array(deg: np.ndarray) -> dict[str, float]:
    if len(deg) == 0:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "min": float(np.min(deg)),
        "median": float(np.median(deg)),
        "mean": float(np.mean(deg)),
        "p95": float(np.percentile(deg, 95)),
        "max": float(np.max(deg)),
    }


def compute_graph_stats(data: HeteroData) -> dict[str, Any]:
    """Compute node/edge counts, degree distributions, and connected default cluster statistics."""
    node_counts = {nt: int(data[nt].num_nodes) for nt in data.node_types}
    node_feature_dims = {nt: int(data[nt].x.shape[1]) for nt in data.node_types}

    primary_edge_types = [et for et in data.edge_types if not et[1].startswith("rev_")]
    edge_stats: dict[str, Any] = {}
    total_primary_edges = 0

    for et in primary_edge_types:
        ei = data[et].edge_index
        et_key = f"({et[0]}, {et[1]}, {et[2]})"
        n_edges = int(ei.shape[1])
        total_primary_edges += n_edges
        src_deg = np.bincount(ei[0].numpy(), minlength=data[et[0]].num_nodes)
        dst_deg = np.bincount(ei[1].numpy(), minlength=data[et[2]].num_nodes)
        et_time = data[et].edge_time.numpy()
        edge_stats[et_key] = {
            "count": n_edges,
            "src_degree": _summarize_degree_array(src_deg),
            "dst_degree": _summarize_degree_array(dst_deg),
            "time_min": float(np.min(et_time)) if n_edges else 0.0,
            "time_max": float(np.max(et_time)) if n_edges else 0.0,
        }

    # Build a borrower contagion projection graph in NetworkX:
    # Links borrowers via (1) guarantor edges, (2) shared device nodes, (3) B2B account transfers
    n_borrowers = int(data["borrower"].num_nodes)
    y_np = data["borrower"].y.numpy()
    G = nx.Graph()
    G.add_nodes_from(range(n_borrowers))

    # 1. Co-guarantor links
    g_ei = data["borrower", "guarantees", "borrower"].edge_index.numpy()
    G.add_edges_from(zip(g_ei[0].tolist(), g_ei[1].tolist()), rel="guarantees")

    # 2. B2B account transfer links (account index == borrower index via 1-to-1 primary owns)
    tr_ei = data["account", "transfers_to", "account"].edge_index.numpy()
    G.add_edges_from(zip(tr_ei[0].tolist(), tr_ei[1].tolist()), rel="transfers_to")

    # 3. Shared device links (connect borrowers sharing a device node into clusters)
    dev_ei = data["borrower", "shares_device", "device"].edge_index.numpy()
    dev_to_borrowers: dict[int, list[int]] = {}
    for b_id, d_id in zip(dev_ei[0].tolist(), dev_ei[1].tolist()):
        dev_to_borrowers.setdefault(d_id, []).append(b_id)

    shared_devices_count = 0
    for b_list in dev_to_borrowers.values():
        if len(b_list) > 1:
            shared_devices_count += 1
            anchor = b_list[0]
            for other in b_list[1:]:
                G.add_edge(anchor, other, rel="shares_device")

    components = list(nx.connected_components(G))
    non_trivial = [c for c in components if len(c) >= 2]
    largest_cc = max((len(c) for c in components), default=0)

    default_clusters = []
    for c in non_trivial:
        nodes = list(c)
        n_def = int(y_np[nodes].sum())
        if n_def >= 2:
            default_clusters.append((len(nodes), n_def, n_def / len(nodes)))

    # Default homophily across contagion edges
    edges_list = list(G.edges())
    if edges_list:
        both_default = sum(1 for u, v in edges_list if y_np[u] == 1 and y_np[v] == 1)
        either_default = sum(1 for u, v in edges_list if y_np[u] == 1 or y_np[v] == 1)
        default_homophily = both_default / len(edges_list)
        risk_contagion_lift = (both_default / max(1, either_default))
    else:
        default_homophily = 0.0
        risk_contagion_lift = 0.0

    proj_degrees = np.array([d for _, d in G.degree()], dtype=np.float32)

    return {
        "total_nodes": sum(node_counts.values()),
        "node_counts": node_counts,
        "node_feature_dims": node_feature_dims,
        "total_primary_edges": total_primary_edges,
        "total_edges_with_reverse": sum(int(data[et].edge_index.shape[1]) for et in data.edge_types),
        "edge_stats": edge_stats,
        "borrower_default_rate": float(y_np.mean()),
        "shared_device_hubs": shared_devices_count,
        "contagion_projection": {
            "edges": G.number_of_edges(),
            "degree_summary": _summarize_degree_array(proj_degrees),
            "connected_components": len(components),
            "non_trivial_clusters_size_ge_2": len(non_trivial),
            "largest_cluster_size": largest_cc,
            "default_enriched_clusters_ge_2_defaulters": len(default_clusters),
            "high_risk_clusters_ge_50pct_default": sum(1 for _, _, rate in default_clusters if rate >= 0.5),
            "default_edge_homophily": float(default_homophily),
            "conditional_contagion_rate": float(risk_contagion_lift),
        },
        "temporal_splits": {
            "train_nodes": int(data["borrower"].train_mask.sum()),
            "val_nodes": int(data["borrower"].val_mask.sum()),
            "test_nodes": int(data["borrower"].test_mask.sum()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build heterogeneous credit risk graph and output stats.")
    parser.add_argument("--csv", type=Path, default=DATA_PATH, help="Path to credit_risk_dataset.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_GRAPH_OUT, help="Output .pt file for HeteroData")
    parser.add_argument("--stats-out", type=Path, default=DEFAULT_STATS_OUT, help="Output JSON file for graph stats")
    parser.add_argument("--no-save", action="store_true", help="Compute and print stats without saving files")
    args = parser.parse_args()

    data, _, _ = build_hetero_graph(csv_path=args.csv)
    stats = compute_graph_stats(data)

    if not args.no_save:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, args.out)
        args.stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"Saved HeteroData -> {args.out}")
        print(f"Saved Stats      -> {args.stats_out}")

    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
