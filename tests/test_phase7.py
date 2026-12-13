"""Tests for Phase 7: LangGraph 13-node orchestration, routing, feedback loop & checkpoints."""

from __future__ import annotations

from pathlib import Path

from langgraph.types import Command

from knowledge_base.ingestion import ingest_knowledge_directory
from orchestration.graph import build_investigation_graph
from tests.test_phase6 import _build_test_environment


def test_langgraph_end_to_end_with_human_interrupt_and_resume(tmp_path: Path, monkeypatch) -> None:
    splits, predictor, p4_dir = _build_test_environment(tmp_path, monkeypatch)
    chroma_dir = str(tmp_path / "chroma")
    ingest_knowledge_directory(
        docs_dir="knowledge_base/documents",
        chroma_dir=chroma_dir,
        prefer_offline_hash=True,
    )

    parts = {
        "train": splits.train,
        "validation": splits.validation,
        "adaptation_train": splits.adaptation_train,
        "adaptation_val": splits.adaptation_val,
    }

    graph = build_investigation_graph(
        reference_df=splits.validation,
        current_df=splits.monitoring,
        holdout_df=splits.holdout_test,
        partitions=parts,
        predictor=predictor,
        phase4_dir=str(p4_dir),
        experiments_dir=str(tmp_path / "exps"),
        chroma_dir=chroma_dir,
        checkpoints_db=tmp_path / "checkpoints.db",
    )

    thread_cfg = {"configurable": {"thread_id": "INC_LG_01"}}
    state_out = graph.invoke(
        {
            "incident_id": "INC_LG_01",
            "profile": "lightweight",
            "monitoring_alert": {"alert_type": "recall_degradation", "severity": "high"},
            "iteration_number": 0,
            "remaining_budget": {"iterations_left": 2, "experiments_left": 4},
            "acceptance_criteria": {
                "min_recall_improvement": 0.0,
                "max_permitted_fpr": 0.15,
                "max_review_workload_per_10k": 2500.0,
                "max_segment_recall_drop": 0.25,
                "max_inference_latency_ms": 100.0,
            },
            "auto_approve": False,
            "cancelled": False,
            "historical_hypotheses": [],
            "experimental_results": [],
            "events_log": [],
            "error_records": [],
        },
        config=thread_cfg,
    )

    # Either paused at human_approval interrupt OR terminated safely if no candidate beat champion
    if "__interrupt__" in state_out:
        resumed = graph.invoke(
            Command(resume={"decision": "approved", "reviewer": "pytest_operator"}),
            config=thread_cfg,
        )
        assert resumed["workflow_status"] in {
            "completed_model_activated",
            "completed_retained_champion",
        }
        assert resumed["final_report"] is not None
    else:
        assert state_out["workflow_status"] in {
            "completed_model_activated",
            "completed_retained_champion",
        }
        assert state_out["final_report"] is not None
