"""RAG retrieval evaluation (Precision@K, Recall@K, MRR) on banking & ML benchmark queries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from knowledge_base.retrieval import search_knowledge_base

RAG_BENCHMARK_QUERIES: list[dict[str, Any]] = [
    {
        "query": "Authorised Push Payment fraud SEPA instant payee verification",
        "expected_sources": ["01_app_fraud_and_sepa_instant"],
    },
    {
        "query": "corporate invoice fraud CEO impersonation BEC split payment evasion",
        "expected_sources": ["02_invoice_fraud_and_bec_typologies"],
    },
    {
        "query": "bank impersonation safe account romance scam repeated beneficiary",
        "expected_sources": ["03_bank_impersonation_and_romance_scams"],
    },
    {
        "query": "XGBoost scale_pos_weight max_depth min_child_weight imbalanced fraud",
        "expected_sources": ["04_xgboost_imbalanced_classification"],
    },
    {
        "query": "Isolation Forest isotonic calibration Brier score ECE ensemble weights",
        "expected_sources": ["06_isolation_forest_and_ensemble_calibration"],
    },
    {
        "query": "PSI Kolmogorov-Smirnov concept drift delayed label maturity",
        "expected_sources": ["07_concept_drift_and_delayed_labels"],
    },
]


def evaluate_rag_retrieval(
    top_k: int = 3,
    chroma_dir: str | Path = "artifacts/chroma_db",
    prefer_offline_hash: bool | None = None,
    queries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure Precision@K, Recall@K, and MRR across curated banking/ML retrieval queries."""
    bench = queries or RAG_BENCHMARK_QUERIES
    precisions: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    per_query: list[dict[str, Any]] = []

    for item in bench:
        q = item["query"]
        expected = set(item["expected_sources"])
        hits = search_knowledge_base(
            query=q,
            top_k=top_k,
            chroma_dir=chroma_dir,
            prefer_offline_hash=prefer_offline_hash,
            exclude_historical_memory=True,
        )
        retrieved_sources = [str(h["source_id"]) for h in hits]
        unique_hits_in_expected = len(set(retrieved_sources) & expected)
        relevant_chunks = sum(1 for src in retrieved_sources if src in expected)

        p_at_k = relevant_chunks / max(len(hits), 1)
        r_at_k = unique_hits_in_expected / max(len(expected), 1)

        rr = 0.0
        for rank, src in enumerate(retrieved_sources, start=1):
            if src in expected:
                rr = 1.0 / rank
                break

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        mrrs.append(rr)
        per_query.append(
            {
                "query": q,
                "expected_sources": sorted(expected),
                "retrieved_sources": retrieved_sources,
                "precision_at_k": round(p_at_k, 4),
                "recall_at_k": round(r_at_k, 4),
                "reciprocal_rank": round(rr, 4),
            }
        )

    n = max(len(bench), 1)
    return {
        "top_k": top_k,
        "num_queries": len(bench),
        "mean_precision_at_k": round(sum(precisions) / n, 4),
        "mean_recall_at_k": round(sum(recalls) / n, 4),
        "mean_reciprocal_rank": round(sum(mrrs) / n, 4),
        "query_results": per_query,
    }