"""Tests for Phase 10: Agent Evaluators, RAG Retrieval Benchmark & Ablation Summary."""

from __future__ import annotations

from pathlib import Path

from evaluation.ablation_and_e2e import collect_ml_and_shortcut_ablations
from evaluation.agent_eval import (
    evaluate_diagnostic_agent,
    evaluate_experimentation_agent,
    evaluate_research_agent,
)
from evaluation.rag_eval import evaluate_rag_retrieval
from knowledge_base.ingestion import ingest_knowledge_directory


def test_rag_benchmark_metrics(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODE", "hash")
    chroma_dir = tmp_path / "chroma_p10"
    ingest_knowledge_directory(
        docs_dir="knowledge_base/documents",
        chroma_dir=chroma_dir,
        prefer_offline_hash=True,
    )

    rag_res = evaluate_rag_retrieval(
        top_k=3,
        chroma_dir=chroma_dir,
        prefer_offline_hash=True,
    )
    assert rag_res["num_queries"] == 6
    assert 0.0 <= rag_res["mean_precision_at_k"] <= 1.0
    assert rag_res["mean_recall_at_k"] >= 0.5
    assert rag_res["mean_reciprocal_rank"] >= 0.5


def test_agent_evaluators_deterministic_checks() -> None:
    diag_eval = evaluate_diagnostic_agent(
        diagnostic_report={
            "affected_segments": ["persona:business"],
            "relevant_fraud_categories": ["invoice", "ceo"],
            "confirmed_findings": ["Recall dropped by 12% on invoice fraud."],
            "evidence_references": ["tool:get_model_metrics"],
        },
        expected_segments={"persona:business"},
        expected_categories={"invoice", "ceo"},
        tool_trace=[{"tool": "get_model_metrics"}, {"tool": "analyse_fraud_subtypes"}],
        latency_sec=1.25,
    )
    assert diag_eval["segment_identification_recall"] == 1.0
    assert diag_eval["fraud_category_recall"] == 1.0
    assert diag_eval["tool_call_allowlist_valid"] is True

    research_eval = evaluate_research_agent(
        hypotheses=[
            {
                "hypothesis_id": "H1",
                "proposed_strategy": "retrain_recent_mature",
                "technical_rationale": "Update splits on recent mature labels.",
                "supporting_evidence": ["02_invoice_fraud_and_bec_typologies"],
                "required_features": ["amount", "acct_txn_count_7d"],
                "affected_component": "xgboost_classifier",
                "experimental_config": {
                    "operation": "retrain_recent_mature",
                    "train_source": "train_plus_recent_mature",
                },
            }
        ],
        known_evidence_ids={"02_invoice_fraud_and_bec_typologies"},
    )
    assert research_eval["feasibility_rate"] == 1.0
    assert research_eval["citation_validity_rate"] == 1.0

    exp_eval = evaluate_experimentation_agent(
        experiment_results=[
            {
                "experiment_id": "E1",
                "status": "completed_feasible_improved",
                "feasible": True,
                "candidate_metrics": {"recall": 0.91},
            },
            {
                "experiment_id": "E2",
                "status": "completed_feasible_no_gain",
                "feasible": True,
                "candidate_metrics": {"recall": 0.85},
            },
        ],
        best_candidate={
            "experiment_id": "E1",
            "candidate_metrics": {"recall": 0.91},
        },
    )
    assert exp_eval["execution_success_rate"] == 1.0
    assert exp_eval["correct_candidate_selection"] is True


def test_collect_ml_and_shortcut_ablations_returns_structure() -> None:
    summary = collect_ml_and_shortcut_ablations()
    assert "models" in summary
    assert "shortcut_sensitivity" in summary
