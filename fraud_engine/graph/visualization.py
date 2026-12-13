"""NetworkX transaction neighborhood visualization data and subgraph inspection."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd

from fraud_engine.graph.feasibility import build_historical_bipartite_graph

logger = logging.getLogger(__name__)


def extract_transaction_neighborhood(
    df: pd.DataFrame,
    transaction_id: str,
    hops: int = 2,
    max_nodes: int = 60,
) -> dict[str, Any]:
    """Extract a historical 1-hop or 2-hop graph neighborhood strictly prior to a transaction."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="raise")

    target_rows = work[work["transaction_id"] == transaction_id]
    if target_rows.empty:
        raise KeyError(f"Transaction ID not found: {transaction_id}")
    target = target_rows.iloc[0]
    ref_ts = target["timestamp"]

    hist_df = work[work["timestamp"] < ref_ts]
    G = build_historical_bipartite_graph(hist_df)

    s_node = f"S::{target['account_id']}"
    b_node = f"B::{target['beneficiary_iban']}"
    if not G.has_node(s_node):
        G.add_node(s_node, node_type="sender", raw_id=str(target["account_id"]))
    if not G.has_node(b_node):
        G.add_node(b_node, node_type="beneficiary", raw_id=str(target["beneficiary_iban"]))

    undirected = G.to_undirected()
    visited: set[str] = {s_node, b_node}
    frontier: set[str] = {s_node, b_node}
    for _ in range(hops):
        next_frontier: set[str] = set()
        for node in frontier:
            for nb in undirected.neighbors(node):
                if nb not in visited:
                    next_frontier.add(nb)
        for nb in sorted(next_frontier):
            if len(visited) >= max_nodes:
                break
            visited.add(nb)
        frontier = next_frontier
        if len(visited) >= max_nodes:
            break

    sub = G.subgraph(visited).copy()
    pos = nx.spring_layout(sub.to_undirected(), seed=42) if sub.number_of_nodes() > 0 else {}

    nodes_payload = [
        {
            "id": n,
            "node_type": data.get("node_type", "unknown"),
            "raw_id": data.get("raw_id", n),
            "is_target_sender": n == s_node,
            "is_target_beneficiary": n == b_node,
            "x": round(float(pos[n][0]), 4) if n in pos else 0.0,
            "y": round(float(pos[n][1]), 4) if n in pos else 0.0,
        }
        for n, data in sub.nodes(data=True)
    ]
    edges_payload = [
        {
            "source": u,
            "target": v,
            "tx_count": int(d.get("tx_count", 0)),
            "total_amount": round(float(d.get("total_amount", 0.0)), 2),
            "avg_amount": round(float(d.get("avg_amount", 0.0)), 2),
            "is_current_edge": (u == s_node and v == b_node),
        }
        for u, v, d in sub.edges(data=True)
    ]

    return {
        "transaction_id": transaction_id,
        "reference_timestamp": ref_ts.isoformat(),
        "hops": hops,
        "node_count": len(nodes_payload),
        "edge_count": len(edges_payload),
        "disclaimer": (
            "Connected components represent observed historical transfer relationships only "
            "and do not imply that all connected accounts form fraudulent networks."
        ),
        "nodes": nodes_payload,
        "edges": edges_payload,
    }


def save_sample_graph_visualizations(
    df: pd.DataFrame,
    output_dir: str | Path = "artifacts/phase3",
    max_examples: int = 3,
) -> Path:
    """Export sample historical transaction neighborhood graphs for inspection."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fraud_rows = df[df["is_fraud"] == 1].tail(max_examples)
    if fraud_rows.empty:
        fraud_rows = df.tail(max_examples)

    samples = [
        extract_transaction_neighborhood(df, str(txn_id), hops=2)
        for txn_id in fraud_rows["transaction_id"].tolist()
    ]
    out_path = out_dir / "sample_transaction_graphs.json"
    out_path.write_text(json.dumps(samples, indent=2), encoding="utf-8")
    logger.info("Saved %d sample transaction neighborhood graphs to %s", len(samples), out_path)
    return out_path
