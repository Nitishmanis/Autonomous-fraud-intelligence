"""Tests for Phase 3: graph feasibility, chronological graph features, visualization & GNN fallback."""

from __future__ import annotations

import pandas as pd

from data_engineering.behavioural_features import compute_behavioural_features
from data_engineering.splitting import create_chronological_splits
from fraud_engine.graph.feasibility import analyze_graph_feasibility
from fraud_engine.graph.features import (
    GRAPH_NUMERIC_FEATURES,
    compute_chronological_graph_features,
)
from fraud_engine.graph.graphsage_model import run_conditional_graphsage
from fraud_engine.graph.visualization import extract_transaction_neighborhood
from tests.test_phase1 import _make_synthetic_synsepa


def test_graph_feasibility_analysis_and_sparse_fallback() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=20, txns_per_account=15)
    # In _make_synthetic_synsepa, beneficiaries are disjoint across accounts -> shared_beneficiaries == 0
    report = analyze_graph_feasibility(txns, min_shared_beneficiaries=5)
    assert report["num_unique_senders"] == 20
    assert report["num_shared_beneficiaries"] == 0
    assert report["is_gnn_justified"] is False

    featured = compute_behavioural_features(txns)
    splits = create_chronological_splits(featured, min_fraud_per_split=1)
    gs_res = run_conditional_graphsage(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        feasibility_report=report,
    )
    assert gs_res.executed is False
    assert gs_res.deferred is True


def test_chronological_graph_features_no_future_leakage() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=10, txns_per_account=12)
    # Force one shared beneficiary across two senders at different timestamps
    txns.loc[txns.index[5], "beneficiary_iban"] = "SHARED_BENE_01"
    txns.loc[txns.index[-1], "beneficiary_iban"] = "SHARED_BENE_01"

    g_orig = compute_chronological_graph_features(txns)
    assert g_orig.iloc[0]["graph_sender_out_degree"] == 0
    assert g_orig.iloc[0]["graph_beneficiary_in_degree"] == 0

    # Perturbing the final row must not alter any earlier row's graph features
    perturbed = txns.copy()
    last_txn_id = g_orig.iloc[-1]["transaction_id"]
    perturbed.loc[perturbed["transaction_id"] == last_txn_id, "amount"] = 500000.0
    perturbed.loc[perturbed["transaction_id"] == last_txn_id, "beneficiary_iban"] = "NEW_BENE_Z"
    g_pert = compute_chronological_graph_features(perturbed)

    cols = list(GRAPH_NUMERIC_FEATURES)
    pd.testing.assert_frame_equal(
        g_orig.iloc[:-1][cols].reset_index(drop=True),
        g_pert.iloc[:-1][cols].reset_index(drop=True),
    )


def test_transaction_neighborhood_visualization_is_prior_only() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=10, txns_per_account=10)
    txns["timestamp_dt"] = pd.to_datetime(txns["timestamp"])
    ordered = txns.sort_values("timestamp_dt").reset_index(drop=True)
    mid_txn = str(ordered.iloc[len(ordered) // 2]["transaction_id"])

    subgraph = extract_transaction_neighborhood(txns, transaction_id=mid_txn, hops=2, max_nodes=30)
    assert subgraph["transaction_id"] == mid_txn
    assert subgraph["node_count"] >= 2
    assert "do not imply" in subgraph["disclaimer"].lower()
