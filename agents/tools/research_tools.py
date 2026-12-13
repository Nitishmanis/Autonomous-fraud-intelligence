"""RAG, SQLite memory, and validation tools for Agent 2 (Research Agent)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend import database as db_mod
from backend.models import Experiment, ExperimentMetric, Hypothesis
from data_engineering.behavioural_features import FEATURE_REGISTRY
from guardrails.validators import (
    ALLOWED_EXPERIMENT_OPERATIONS,
    HYPERPARAMETER_BOUNDS,
    validate_hypothesis_proposal,
    validate_tool_access,
)
from knowledge_base.retrieval import search_knowledge_base


class ResearchToolbox:
    """Provides grounded RAG retrieval, SQLite experiment history, and feasibility checks."""

    def __init__(self, chroma_dir: str | Path = "artifacts/chroma_db") -> None:
        self.chroma_dir = chroma_dir
        self.tool_trace: list[dict[str, Any]] = []

    def _record(self, tool_name: str, args: dict[str, Any], result: Any) -> Any:
        validate_tool_access("research_agent", tool_name)
        self.tool_trace.append({"tool": tool_name, "args": args})
        return result

    def retrieve_research_documents(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        hits = search_knowledge_base(query=query, top_k=top_k, chroma_dir=self.chroma_dir)
        return self._record("retrieve_research_documents", {"query": query, "top_k": top_k}, hits)

    def search_research_literature(self, topic: str, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        hits = search_knowledge_base(
            query=query, top_k=top_k, topic=topic, chroma_dir=self.chroma_dir
        )
        return self._record(
            "search_research_literature", {"topic": topic, "query": query}, hits
        )

    def retrieve_banking_context(self, query: str = "APP fraud SEPA instant invoice BEC") -> list[dict[str, Any]]:
        hits = search_knowledge_base(
            query=query, top_k=3, doc_type="curated_research", chroma_dir=self.chroma_dir
        )
        return self._record("retrieve_banking_context", {"query": query}, hits)

    def retrieve_experiment_history(self, limit: int = 10) -> list[dict[str, Any]]:
        try:
            with db_mod.SessionLocal() as db:
                exps = (
                    db.query(Experiment)
                    .order_by(Experiment.created_at.desc())
                    .limit(limit)
                    .all()
                )
                out = []
                for e in exps:
                    m = (
                        db.query(ExperimentMetric)
                        .filter(ExperimentMetric.experiment_id == e.experiment_id)
                        .first()
                    )
                    out.append(
                        {
                            "experiment_id": e.experiment_id,
                            "hypothesis_id": e.hypothesis_id,
                            "operation": (e.model_config or {}).get("operation"),
                            "status": e.status,
                            "recall": m.recall if m else None,
                            "fpr": m.false_positive_rate if m else None,
                            "pr_auc": m.average_precision if m else None,
                        }
                    )
        except Exception:
            out = []
        return self._record("retrieve_experiment_history", {"limit": limit}, out)

    def get_available_features(self) -> list[str]:
        feats = sorted(list(FEATURE_REGISTRY.keys()) + ["anomaly_score"])
        return self._record("get_available_features", {}, feats)

    def get_current_model_configuration(self) -> dict[str, Any]:
        p4_path = Path("artifacts/phase4/phase4_results.json")
        if p4_path.exists():
            cfg = json.loads(p4_path.read_text(encoding="utf-8"))
        else:
            cfg = {"model_version": "v1.0_phase4", "ensemble_selection": {"selected_strategy": "xgb_only"}}
        return self._record("get_current_model_configuration", {}, cfg)

    def get_experiment_constraints(self) -> dict[str, Any]:
        res = {
            "allowed_operations": sorted(ALLOWED_EXPERIMENT_OPERATIONS),
            "hyperparameter_bounds": HYPERPARAMETER_BOUNDS,
            "holdout_test_accessible": False,
        }
        return self._record("get_experiment_constraints", {}, res)

    def compare_previous_hypotheses(self, incident_id: str) -> list[dict[str, Any]]:
        try:
            with db_mod.SessionLocal() as db:
                hyps = (
                    db.query(Hypothesis)
                    .filter(Hypothesis.incident_id == incident_id)
                    .order_by(Hypothesis.created_at.desc())
                    .limit(15)
                    .all()
                )
                res = [
                    {
                        "hypothesis_id": h.hypothesis_id,
                        "strategy": h.proposed_strategy,
                        "status": h.status,
                        "iteration": h.iteration,
                    }
                    for h in hyps
                ]
        except Exception:
            res = []
        return self._record("compare_previous_hypotheses", {"incident_id": incident_id}, res)

    def validate_hypothesis_feasibility(
        self,
        hypothesis_dict: dict[str, Any],
        known_evidence_ids: set[str] | None = None,
        existing_signatures: set[str] | None = None,
    ) -> dict[str, Any]:
        ok, errs = validate_hypothesis_proposal(
            hypothesis_dict,
            known_evidence_ids=known_evidence_ids,
            existing_signatures=existing_signatures,
        )
        return self._record(
            "validate_hypothesis_feasibility",
            {"hypothesis_id": hypothesis_dict.get("hypothesis_id")},
            {"valid": ok, "errors": errs},
        )
