"""Graph feasibility analysis on historical sender-beneficiary relationships (Phase 3)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_historical_bipartite_graph(df: pd.DataFrame) -> nx.DiGraph:
    """Build a directed sender -> beneficiary graph aggregated over the given DataFrame.

    Node IDs are prefixed ('S::' for sender account_id, 'B::' for beneficiary_iban)
    to maintain a clean bipartite representation even if identifier namespaces overlap.
    """
    G = nx.DiGraph()
    if df.empty:
        return G

    edge_agg = (
        df.groupby(["account_id", "beneficiary_iban"], observed=True)
        .agg(
            tx_count=("transaction_id", "count"),
            total_amount=("amount", "sum"),
            avg_amount=("amount", "mean"),
            fraud_count=("is_fraud", "sum"),
            last_timestamp=("timestamp", "max"),
        )
        .reset_index()
    )

    for row in edge_agg.itertuples(index=False):
        s_node = f"S::{row.account_id}"
        b_node = f"B::{row.beneficiary_iban}"
        if not G.has_node(s_node):
            G.add_node(s_node, node_type="sender", raw_id=str(row.account_id))
        if not G.has_node(b_node):
            G.add_node(b_node, node_type="beneficiary", raw_id=str(row.beneficiary_iban))
        G.add_edge(
            s_node,
            b_node,
            tx_count=int(row.tx_count),
            total_amount=float(row.total_amount),
            avg_amount=float(row.avg_amount),
            fraud_count=int(row.fraud_count),
            last_timestamp=str(row.last_timestamp),
        )
    return G


def analyze_graph_feasibility(
    train_df: pd.DataFrame,
    min_shared_beneficiaries: int = 50,
    min_shared_beneficiary_ratio: float = 0.02,
    min_largest_component_size: int = 25,
    min_repeated_edge_ratio: float = 0.10,
) -> dict[str, Any]:
    """Measure graph connectivity, sparsity, and fraud distribution on training history.

    Determines whether GraphSAGE is empirically justified or should defer to tabular
    graph features + visualization.
    """
    G = build_historical_bipartite_graph(train_df)
    sender_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "sender"]
    bene_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "beneficiary"]

    num_senders = len(sender_nodes)
    num_beneficiaries = len(bene_nodes)
    num_edges = G.number_of_edges()

    repeated_edges = sum(1 for _, _, d in G.edges(data=True) if d.get("tx_count", 0) >= 2)
    repeated_edge_ratio = float(repeated_edges / num_edges) if num_edges else 0.0

    shared_benes = [b for b in bene_nodes if G.in_degree(b) >= 2]
    num_shared_beneficiaries = len(shared_benes)
    shared_beneficiary_ratio = (
        float(num_shared_beneficiaries / num_beneficiaries) if num_beneficiaries else 0.0
    )

    undirected = G.to_undirected()
    components = list(nx.connected_components(undirected))
    comp_sizes = sorted([len(c) for c in components], reverse=True)

    total_nodes = G.number_of_nodes()
    sparse_nodes = sum(1 for n in undirected.nodes() if undirected.degree(n) <= 1)
    pct_sparse = float(sparse_nodes / total_nodes) if total_nodes else 1.0

    # Fraud distribution across multi-sender vs single-sender components
    node_to_comp_size: dict[str, int] = {}
    node_to_sender_count: dict[str, int] = {}
    for comp in components:
        c_size = len(comp)
        s_cnt = sum(1 for n in comp if n.startswith("S::"))
        for n in comp:
            node_to_comp_size[n] = c_size
            node_to_sender_count[n] = s_cnt

    work = train_df[["account_id", "beneficiary_iban", "is_fraud"]].copy()
    work["comp_sender_count"] = work["account_id"].map(
        lambda a: node_to_sender_count.get(f"S::{a}", 1)
    )
    bene_in_deg = {b.removeprefix("B::"): G.in_degree(b) for b in bene_nodes}
    work["is_shared_bene"] = work["beneficiary_iban"].map(lambda b: bene_in_deg.get(b, 0) >= 2)

    multi_sender_mask = work["comp_sender_count"] >= 2
    multi_sender_txns = int(multi_sender_mask.sum())
    single_sender_txns = int((~multi_sender_mask).sum())

    multi_sender_fraud_rate = (
        float(work.loc[multi_sender_mask, "is_fraud"].mean()) if multi_sender_txns else 0.0
    )
    single_sender_fraud_rate = (
        float(work.loc[~multi_sender_mask, "is_fraud"].mean()) if single_sender_txns else 0.0
    )

    shared_bene_txns = int(work["is_shared_bene"].sum())
    shared_bene_fraud_rate = (
        float(work.loc[work["is_shared_bene"], "is_fraud"].mean()) if shared_bene_txns else 0.0
    )

    largest_comp = comp_sizes[0] if comp_sizes else 0
    checks = {
        "has_sufficient_shared_beneficiaries": num_shared_beneficiaries >= min_shared_beneficiaries,
        "has_sufficient_shared_ratio": shared_beneficiary_ratio >= min_shared_beneficiary_ratio,
        "has_non_trivial_component": largest_comp >= min_largest_component_size,
        "has_repeated_relationships": repeated_edge_ratio >= min_repeated_edge_ratio,
        "multi_sender_components_exist": multi_sender_txns > 0,
    }
    is_justified = all(checks.values())

    if is_justified:
        reason = (
            "Graph exhibits meaningful multi-sender connectivity and repeated transfer edges; "
            "GraphSAGE may be evaluated alongside historical tabular graph features."
        )
    else:
        failed = [k for k, v in checks.items() if not v]
        reason = (
            f"Graph connectivity is sparse or predominantly star-shaped (failed checks: {failed}). "
            "Per Section 12 fallback policy, defer GraphSAGE from the mandatory pipeline and "
            "feed chronological NetworkX/DSU graph statistics into XGBoost while retaining visualization."
        )

    report = {
        "num_unique_senders": num_senders,
        "num_unique_beneficiaries": num_beneficiaries,
        "num_unique_directed_edges": num_edges,
        "num_repeated_relationships": repeated_edges,
        "repeated_edge_ratio": round(repeated_edge_ratio, 6),
        "num_shared_beneficiaries": num_shared_beneficiaries,
        "shared_beneficiary_ratio": round(shared_beneficiary_ratio, 6),
        "num_connected_components": len(comp_sizes),
        "largest_component_size": largest_comp,
        "median_component_size": float(np.median(comp_sizes)) if comp_sizes else 0.0,
        "top_10_component_sizes": comp_sizes[:10],
        "pct_isolated_or_sparse_entities": round(pct_sparse, 6),
        "fraud_distribution": {
            "multi_sender_component_txns": multi_sender_txns,
            "multi_sender_component_fraud_rate": round(multi_sender_fraud_rate, 6),
            "single_sender_component_txns": single_sender_txns,
            "single_sender_component_fraud_rate": round(single_sender_fraud_rate, 6),
            "shared_beneficiary_txns": shared_bene_txns,
            "shared_beneficiary_fraud_rate": round(shared_bene_fraud_rate, 6),
        },
        "feasibility_checks": checks,
        "is_gnn_justified": is_justified,
        "decision_reason": reason,
    }
    logger.info(
        "Graph feasibility: senders=%d, benes=%d, shared_benes=%d (%.2f%%), largest_comp=%d, gnn_justified=%s",
        num_senders,
        num_beneficiaries,
        num_shared_beneficiaries,
        shared_beneficiary_ratio * 100,
        largest_comp,
        is_justified,
    )
    return report


def save_graph_feasibility_report(
    report: dict[str, Any],
    output_dir: str | Path = "artifacts/phase3",
) -> Path:
    """Persist graph feasibility report in JSON and Markdown formats."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "graph_feasibility_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Graph Connectivity & GNN Feasibility Report",
        "",
        f"- **Unique Senders**: `{report['num_unique_senders']:,}`",
        f"- **Unique Beneficiaries**: `{report['num_unique_beneficiaries']:,}`",
        f"- **Unique Directed Edges**: `{report['num_unique_directed_edges']:,}`",
        f"- **Repeated Relationships (tx >= 2)**: `{report['num_repeated_relationships']:,}` ({report['repeated_edge_ratio'] * 100:.2f}%)",
        f"- **Shared Beneficiaries (in-degree >= 2)**: `{report['num_shared_beneficiaries']:,}` ({report['shared_beneficiary_ratio'] * 100:.2f}%)",
        f"- **Connected Components**: `{report['num_connected_components']:,}` (largest = `{report['largest_component_size']:,}`)",
        f"- **Sparse Entities (degree <= 1)**: `{report['pct_isolated_or_sparse_entities'] * 100:.2f}%`",
        "",
        "## Fraud Distribution Across Graph Structure",
        f"- Multi-sender component txns: `{report['fraud_distribution']['multi_sender_component_txns']:,}` (fraud rate = `{report['fraud_distribution']['multi_sender_component_fraud_rate'] * 100:.3f}%`)",
        f"- Single-sender component txns: `{report['fraud_distribution']['single_sender_component_txns']:,}` (fraud rate = `{report['fraud_distribution']['single_sender_component_fraud_rate'] * 100:.3f}%`)",
        f"- Shared-beneficiary txns: `{report['fraud_distribution']['shared_beneficiary_txns']:,}` (fraud rate = `{report['fraud_distribution']['shared_beneficiary_fraud_rate'] * 100:.3f}%`)",
        "",
        "## GNN Decision",
        f"- **GNN Justified**: `{report['is_gnn_justified']}`",
        f"- **Rationale**: {report['decision_reason']}",
    ]
    (out_dir / "graph_feasibility_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return json_path
