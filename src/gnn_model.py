"""Temporal Heterogeneous Graph Neural Network for Systemic Credit Risk & Contagion Detection."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, Linear, to_hetero

from src.graph_builder import DEFAULT_GRAPH_OUT

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GNN_PATH = BASE_DIR / "models" / "hetero_gnn.pt"


class BaseTemporalGNN(nn.Module):
    """Base homogeneous GNN architecture converted via ``to_hetero`` for heterogeneous graphs.

    Uses ``Linear`` input projections, two residual ``GATv2Conv`` layers with
    1D temporal edge attributes (``add_self_loops=False`` for bipartite safety),
    and a binary classification logit head.
    """

    def __init__(self, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_lin = Linear(-1, hidden_dim)
        self.conv1 = GATv2Conv(
            (-1, -1),
            hidden_dim,
            heads=heads,
            concat=False,
            dropout=dropout,
            add_self_loops=False,
            edge_dim=1,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATv2Conv(
            (-1, -1),
            hidden_dim,
            heads=heads,
            concat=False,
            dropout=dropout,
            add_self_loops=False,
            edge_dim=1,
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h0 = F.relu(self.in_lin(x))
        h1 = self.conv1(h0, edge_index, edge_attr)
        h1 = F.relu(self.norm1(h0 + self.dropout(h1)))
        h2 = self.conv2(h1, edge_index, edge_attr)
        h2 = F.relu(self.norm2(h1 + self.dropout(h2)))
        # Concatenate initial borrower representation with 2-hop contagion representation
        out = self.classifier(torch.cat([h0, h2], dim=-1))
        return out.squeeze(-1)


class BinaryFocalLoss(nn.Module):
    """Class-balanced Binary Focal Loss for imbalanced credit default prediction."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0, pos_weight: float | None = None) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        pw = (
            torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
            if self.pos_weight is not None
            else None
        )
        bce = F.binary_cross_entropy_with_logits(logits, targets_f, pos_weight=pw, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
        focal_weight = alpha_t * torch.pow(1.0 - pt, self.gamma)
        return (focal_weight * bce).mean()


def build_temporal_graph_view(
    data: HeteroData,
    max_time: float,
    decay_lambda: float = 1.5,
) -> tuple[HeteroData, dict[tuple[str, str, str], torch.Tensor]]:
    """Filter edges strictly at ``edge_time <= max_time`` and compute exponential temporal weights.

    Prevents future-window edges from leaking into earlier train/validation evaluations.
    """
    filtered = HeteroData()
    for nt in data.node_types:
        filtered[nt].x = data[nt].x
        for attr in ("y", "timestamp", "train_mask", "val_mask", "test_mask"):
            if hasattr(data[nt], attr):
                setattr(filtered[nt], attr, getattr(data[nt], attr))

    temporal_edge_attr: dict[tuple[str, str, str], torch.Tensor] = {}
    for et in data.edge_types:
        store = data[et]
        et_time = store.edge_time
        mask = et_time <= max_time
        ei = store.edge_index[:, mask]
        kept_time = et_time[mask]

        filtered[et].edge_index = ei
        filtered[et].edge_time = kept_time
        if hasattr(store, "edge_attr"):
            filtered[et].edge_attr = store.edge_attr[mask]

        # Exponential decay weight in (0, 1] emphasizing recent contagion activity
        age_norm = torch.clamp(max_time - kept_time, min=0.0) / 365.0
        w = torch.exp(-decay_lambda * age_norm).unsqueeze(-1)
        temporal_edge_attr[et] = w

    return filtered, temporal_edge_attr


def create_hetero_gnn(
    data: HeteroData,
    hidden_dim: int = 64,
    heads: int = 4,
    dropout: float = 0.25,
) -> nn.Module:
    """Instantiate ``BaseTemporalGNN`` wrapped with ``to_hetero`` and materialize lazy params."""
    base = BaseTemporalGNN(hidden_dim=hidden_dim, heads=heads, dropout=dropout)
    hetero = to_hetero(base, data.metadata(), aggr="mean")
    # Materialize lazy Linear/GATv2Conv parameters
    with torch.no_grad():
        dummy_ea = {et: torch.ones((data[et].edge_index.shape[1], 1), dtype=torch.float32) for et in data.edge_types}
        _ = hetero(data.x_dict, data.edge_index_dict, dummy_ea)
    return hetero


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select decision threshold maximizing F1 score on validation probabilities."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_vals = 2.0 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-9)
    best_idx = int(np.argmax(f1_vals))
    return float(thresholds[best_idx])


def train_hetero_gnn(
    graph_path: Path = DEFAULT_GRAPH_OUT,
    save_path: Path = DEFAULT_GNN_PATH,
    epochs: int = 80,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    hidden_dim: int = 64,
    heads: int = 4,
    dropout: float = 0.25,
    decay_lambda: float = 1.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the temporal Heterogeneous GNN with zero temporal leakage and save weights."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data: HeteroData = torch.load(graph_path, weights_only=False)

    b_times = data["borrower"].timestamp
    train_mask = data["borrower"].train_mask
    val_mask = data["borrower"].val_mask
    test_mask = data["borrower"].test_mask

    train_max_time = float(b_times[train_mask].max().item())
    val_max_time = float(b_times[val_mask].max().item())
    test_max_time = float(b_times[test_mask].max().item())

    # Strict leak-free temporal views:
    # - Training only sees edges up to train_max_time
    # - Validation sees edges up to val_max_time
    train_data, train_ea = build_temporal_graph_view(data, train_max_time, decay_lambda=decay_lambda)
    val_data, val_ea = build_temporal_graph_view(data, val_max_time, decay_lambda=decay_lambda)

    model = create_hetero_gnn(train_data, hidden_dim=hidden_dim, heads=heads, dropout=dropout).to(device)
    train_data = train_data.to(device)
    train_ea = {k: v.to(device) for k, v in train_ea.items()}
    val_data = val_data.to(device)
    val_ea = {k: v.to(device) for k, v in val_ea.items()}

    y_all = data["borrower"].y.to(device)
    tr_idx = train_mask.to(device)
    va_idx = val_mask.to(device)

    pos_count = float((y_all[tr_idx] == 1).sum().item())
    neg_count = float((y_all[tr_idx] == 0).sum().item())
    pos_weight = min(4.0, neg_count / max(1.0, pos_count))

    criterion = BinaryFocalLoss(alpha=0.68, gamma=2.0, pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_val_pr_auc = -1.0
    best_state = None
    best_epoch = 0
    history: list[dict[str, float]] = []

    y_val_np = y_all[va_idx].detach().cpu().numpy()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train_data.x_dict, train_data.edge_index_dict, train_ea)["borrower"]
        loss = criterion(logits[tr_idx], y_all[tr_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_data.x_dict, val_data.edge_index_dict, val_ea)["borrower"]
            val_probs = torch.sigmoid(val_logits[va_idx]).detach().cpu().numpy()
            val_roc = float(roc_auc_score(y_val_np, val_probs))
            val_pr = float(average_precision_score(y_val_np, val_probs))

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "val_roc_auc": val_roc,
                "val_pr_auc": val_pr,
            }
        )

        if val_pr > best_val_pr_auc:
            best_val_pr_auc = val_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs} | loss={loss.item():.4f} | "
                f"val_ROC-AUC={val_roc:.4f} | val_PR-AUC={val_pr:.4f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(val_data.x_dict, val_data.edge_index_dict, val_ea)["borrower"]
        val_probs = torch.sigmoid(val_logits[va_idx]).detach().cpu().numpy()

    best_threshold = find_optimal_f1_threshold(y_val_np, val_probs)
    val_f1 = float(f1_score(y_val_np, (val_probs >= best_threshold).astype(int), zero_division=0))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "config": {
            "hidden_dim": hidden_dim,
            "heads": heads,
            "dropout": dropout,
            "decay_lambda": decay_lambda,
            "pos_weight": pos_weight,
        },
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_pr_auc,
        "best_val_f1": val_f1,
        "best_threshold": best_threshold,
        "temporal_cutoffs": {
            "train_max": train_max_time,
            "val_max": val_max_time,
            "test_max": test_max_time,
        },
        "history": history,
    }
    torch.save(checkpoint, save_path)
    print(
        f"Saved HeteroGNN -> {save_path} (best_epoch={best_epoch}, "
        f"val_PR-AUC={best_val_pr_auc:.4f}, val_F1={val_f1:.4f}, threshold={best_threshold:.4f})"
    )
    return checkpoint


def load_trained_gnn(
    data: HeteroData,
    checkpoint_path: Path = DEFAULT_GNN_PATH,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load saved HeteroGNN weights and config cleanly."""
    dev = device or torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=False)
    cfg = ckpt["config"]
    model = create_hetero_gnn(
        data,
        hidden_dim=cfg["hidden_dim"],
        heads=cfg["heads"],
        dropout=cfg["dropout"],
    ).to(dev)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Temporal Heterogeneous GNN for credit risk.")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH_OUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_GNN_PATH)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    args = parser.parse_args()
    train_hetero_gnn(
        graph_path=args.graph,
        save_path=args.out,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
    )


if __name__ == "__main__":
    main()
