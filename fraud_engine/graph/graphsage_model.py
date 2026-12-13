"""Conditional GraphSAGE model (PyTorch Geometric) with documented feasibility fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class GraphSAGEResult:
    """Outcome of conditional GraphSAGE evaluation or documented deferral."""

    executed: bool
    deferred: bool
    reason: str
    validation_metrics: dict[str, Any] | None = None
    monitoring_metrics: dict[str, Any] | None = None


def run_conditional_graphsage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    feasibility_report: dict[str, Any],
    enable_graphsage_if_feasible: bool = True,
    hidden_channels: int = 32,
    epochs: int = 15,
    lr: float = 0.005,
    random_seed: int = 42,
) -> GraphSAGEResult:
    """Run GraphSAGE only when graph feasibility holds and PyTorch Geometric is installed.

    Per Section 12 of the specification, if the graph is too sparse or lacks meaningful
    multi-sender structure, GraphSAGE is cleanly deferred and tabular graph statistics
    are used inside XGBoost instead.
    """
    if not enable_graphsage_if_feasible:
        return GraphSAGEResult(
            executed=False,
            deferred=True,
            reason="GraphSAGE disabled by configuration; using historical graph features in XGBoost.",
        )

    if not feasibility_report.get("is_gnn_justified", False):
        reason = feasibility_report.get(
            "decision_reason",
            "Graph feasibility analysis did not support GNN modeling.",
        )
        logger.info("Deferring GraphSAGE: %s", reason)
        return GraphSAGEResult(executed=False, deferred=True, reason=reason)

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch_geometric.nn import SAGEConv
    except ImportError as exc:
        reason = (
            f"Graph feasibility passed, but PyTorch / PyTorch Geometric is not installed ({exc}). "
            "Install optional extra `uv sync --extra graph_gnn` to enable GraphSAGE; "
            "falling back to chronological graph features in XGBoost."
        )
        logger.warning(reason)
        return GraphSAGEResult(executed=False, deferred=True, reason=reason)

    from evaluation.metrics import (
        compute_classification_and_banking_metrics,
        select_threshold_for_target_fpr,
    )

    torch.manual_seed(random_seed)
    all_nodes = pd.Index(
        pd.concat(
            [
                train_df["account_id"].map(lambda x: f"S::{x}"),
                train_df["beneficiary_iban"].map(lambda x: f"B::{x}"),
                val_df["account_id"].map(lambda x: f"S::{x}"),
                val_df["beneficiary_iban"].map(lambda x: f"B::{x}"),
                monitor_df["account_id"].map(lambda x: f"S::{x}"),
                monitor_df["beneficiary_iban"].map(lambda x: f"B::{x}"),
            ]
        ).unique()
    )
    node_to_idx = {node: i for i, node in enumerate(all_nodes)}

    # Build strictly training-period graph structure (no validation/monitoring edges!)
    tr_s = [node_to_idx[f"S::{a}"] for a in train_df["account_id"]]
    tr_b = [node_to_idx[f"B::{b}"] for b in train_df["beneficiary_iban"]]
    edge_index = torch.tensor([tr_s + tr_b, tr_b + tr_s], dtype=torch.long)

    # Simple leak-free structural node features from training graph only
    num_nodes = len(all_nodes)
    node_x = torch.zeros((num_nodes, 4), dtype=torch.float32)
    for i, node in enumerate(all_nodes):
        node_x[i, 0] = 1.0 if str(node).startswith("S::") else 0.0
        node_x[i, 1] = 1.0 if str(node).startswith("B::") else 0.0
    deg = torch.bincount(edge_index[0], minlength=num_nodes).float()
    node_x[:, 2] = torch.log1p(deg)
    node_x[:, 3] = (deg > 0).float()

    class EdgeFraudGraphSAGE(nn.Module):
        def __init__(self, in_dim: int, hid: int) -> None:
            super().__init__()
            self.conv1 = SAGEConv(in_dim, hid)
            self.conv2 = SAGEConv(hid, hid)
            self.head = nn.Sequential(
                nn.Linear(hid * 2 + 1, hid),
                nn.ReLU(),
                nn.Linear(hid, 1),
            )

        def forward(
            self,
            x: torch.Tensor,
            ei: torch.Tensor,
            src_idx: torch.Tensor,
            dst_idx: torch.Tensor,
            log_amt: torch.Tensor,
        ) -> torch.Tensor:
            h = F.relu(self.conv1(x, ei))
            h = F.relu(self.conv2(h, ei))
            edge_repr = torch.cat([h[src_idx], h[dst_idx], log_amt.unsqueeze(1)], dim=1)
            return self.head(edge_repr).squeeze(1)

    model = EdgeFraudGraphSAGE(4, hidden_channels)
    y_train = torch.tensor(train_df["is_fraud"].to_numpy(dtype=float), dtype=torch.float32)
    pos_weight = torch.tensor([(len(y_train) - y_train.sum()) / max(y_train.sum(), 1.0)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    tr_src = torch.tensor(tr_s, dtype=torch.long)
    tr_dst = torch.tensor(tr_b, dtype=torch.long)
    tr_amt = torch.tensor(train_df["log_amount"].to_numpy(dtype=float), dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(node_x, edge_index, tr_src, tr_dst, tr_amt)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_src = torch.tensor([node_to_idx[f"S::{a}"] for a in val_df["account_id"]], dtype=torch.long)
        val_dst = torch.tensor([node_to_idx[f"B::{b}"] for b in val_df["beneficiary_iban"]], dtype=torch.long)
        val_amt = torch.tensor(val_df["log_amount"].to_numpy(dtype=float), dtype=torch.float32)
        val_probs = torch.sigmoid(model(node_x, edge_index, val_src, val_dst, val_amt)).numpy()

        mon_src = torch.tensor([node_to_idx[f"S::{a}"] for a in monitor_df["account_id"]], dtype=torch.long)
        mon_dst = torch.tensor([node_to_idx[f"B::{b}"] for b in monitor_df["beneficiary_iban"]], dtype=torch.long)
        mon_amt = torch.tensor(monitor_df["log_amount"].to_numpy(dtype=float), dtype=torch.float32)
        mon_probs = torch.sigmoid(model(node_x, edge_index, mon_src, mon_dst, mon_amt)).numpy()

    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    threshold = select_threshold_for_target_fpr(y_val, val_probs, target_fpr=0.01)
    val_metrics = compute_classification_and_banking_metrics(
        y_true=y_val,
        y_prob=val_probs,
        threshold=threshold,
        amounts=val_df["amount"].to_numpy(),
    )
    mon_metrics = compute_classification_and_banking_metrics(
        y_true=monitor_df["is_fraud"].to_numpy(dtype=int),
        y_prob=mon_probs,
        threshold=threshold,
        amounts=monitor_df["amount"].to_numpy(),
    )

    return GraphSAGEResult(
        executed=True,
        deferred=False,
        reason="GraphSAGE trained on training-period graph snapshot.",
        validation_metrics=val_metrics,
        monitoring_metrics=mon_metrics,
    )
