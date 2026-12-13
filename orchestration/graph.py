"""LangGraph 13-node autonomous fraud model improvement state machine (Section 25)."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.diagnostic.agent import run_diagnostic_agent
from agents.experimentation.agent import run_experimentation_agent
from agents.llm_gateway import LLMGateway
from agents.research.agent import run_research_agent
from backend import database as db_mod
from backend.models import Investigation
from fraud_engine.inference.predictor import FraudPredictor
from model_registry.registry import activate_validated_model, register_human_approval
from model_registry.validation import run_independent_holdout_validation
from orchestration.checkpoints import create_sqlite_checkpointer
from orchestration.routing import (
    route_after_candidate_evaluation,
    route_after_diagnosis,
    route_after_human_approval,
    route_after_hypothesis_validation,
    route_after_independent_validation,
)
from orchestration.state import InvestigationState

logger = logging.getLogger(__name__)


def _event(node: str, message: str, details: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "node": node,
            "message": message,
            "details": details or {},
        }
    ]


def _sync_investigation_db(state: InvestigationState, node: str, status: str) -> None:
    db_mod.init_db()
    with db_mod.SessionLocal() as db:
        inv = db.get(Investigation, state["incident_id"])
        if inv is None:
            inv = Investigation(
                incident_id=state["incident_id"],
                alert_id=(state.get("monitoring_alert") or {}).get("alert_id"),
                status=status,
                current_node=node,
                iteration_number=state.get("iteration_number", 0),
                resource_budget=state.get("remaining_budget"),
            )
            db.add(inv)
        else:
            inv.status = status
            inv.current_node = node
            inv.iteration_number = state.get("iteration_number", inv.iteration_number)
            inv.resource_budget = state.get("remaining_budget", inv.resource_budget)
            best = state.get("best_candidate")
            if best:
                inv.best_candidate_model_id = best.get("candidate_model_id")
            inv.updated_at = datetime.now(timezone.utc)
        db.commit()


def build_investigation_graph(
    reference_df: pd.DataFrame | None = None,
    current_df: pd.DataFrame | None = None,
    holdout_df: pd.DataFrame | None = None,
    partitions: dict[str, pd.DataFrame] | None = None,
    predictor: FraudPredictor | None = None,
    llm_gateway: LLMGateway | None = None,
    phase4_dir: str = "artifacts/phase4",
    experiments_dir: str = "artifacts/experiments",
    chroma_dir: str = "artifacts/chroma_db",
    checkpoints_db: str | Path = "artifacts/langgraph_checkpoints.db",
):
    """Compile the 13-node LangGraph workflow with persistent SQLite checkpointing."""
    gateway = llm_gateway or LLMGateway()

    def _get_data(profile: str) -> tuple[pd.DataFrame, pd.DataFrame, FraudPredictor]:
        pred = predictor or FraudPredictor.from_artifacts(phase4_dir)
        if reference_df is not None and current_df is not None:
            return reference_df, current_df, pred
        g_dir = Path("data/features") / f"graph_{profile}"
        ref = pd.read_parquet(g_dir / "validation.parquet")
        sim5 = Path("data/simulations/scenario5_emerging_fraud_shift.parquet")
        cur = pd.read_parquet(sim5) if sim5.exists() else pd.read_parquet(g_dir / "monitoring.parquet")
        return ref, cur, pred

    def receive_alert(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "receive_alert", "running")
        return {
            "current_node": "receive_alert",
            "workflow_status": "running",
            "iteration_number": state.get("iteration_number", 0),
            "events_log": _event("receive_alert", "Monitoring alert received", state.get("monitoring_alert")),
        }

    def validate_alert(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "validate_alert", "running")
        alert = state.get("monitoring_alert") or {}
        if not alert:
            return {
                "current_node": "validate_alert",
                "error_records": ["Empty monitoring alert payload."],
                "events_log": _event("validate_alert", "Alert validation failed"),
            }
        return {
            "current_node": "validate_alert",
            "events_log": _event("validate_alert", f"Validated alert type={alert.get('alert_type')}"),
        }

    def diagnostic_agent_node(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "diagnostic_agent", "diagnosing")
        ref, cur, pred = _get_data(state.get("profile", "lightweight"))
        report, _ = run_diagnostic_agent(
            incident_id=state["incident_id"],
            alert=state.get("monitoring_alert") or {},
            reference_df=ref,
            current_df=cur,
            predictor=pred,
            llm_gateway=gateway,
            chroma_dir=chroma_dir,
        )
        return {
            "current_node": "diagnostic_agent",
            "diagnostic_report": report,
            "research_objective": report.get("research_objective", ""),
            "events_log": _event(
                "diagnostic_agent",
                f"Diagnosis complete (sufficient_evidence={report.get('sufficient_evidence')})",
            ),
        }

    def validate_diagnosis(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "validate_diagnosis", "running")
        diag = state.get("diagnostic_report") or {}
        return {
            "current_node": "validate_diagnosis",
            "events_log": _event(
                "validate_diagnosis",
                f"Confirmed findings={len(diag.get('confirmed_findings', []))}",
            ),
        }

    def research_agent_node(state: InvestigationState) -> dict[str, Any]:
        next_iter = int(state.get("iteration_number", 0)) + 1
        budget = dict(state.get("remaining_budget") or {})
        budget["iterations_left"] = max(0, int(budget.get("iterations_left", 1)) - 1)
        _sync_investigation_db({**state, "iteration_number": next_iter, "remaining_budget": budget}, "research_agent", "researching")

        res, _ = run_research_agent(
            incident_id=state["incident_id"],
            diagnostic_report=state.get("diagnostic_report") or {},
            iteration=next_iter,
            prior_experiment_results=state.get("experimental_results") or [],
            historical_hypotheses=state.get("historical_hypotheses") or [],
            llm_gateway=gateway,
            chroma_dir=chroma_dir,
        )
        hyps = res.get("valid_hypotheses") or []
        return {
            "current_node": "research_agent",
            "iteration_number": next_iter,
            "remaining_budget": budget,
            "retrieved_evidence": res.get("retrieved_evidence", []),
            "current_hypotheses": hyps,
            "historical_hypotheses": hyps,
            "events_log": _event(
                "research_agent",
                f"Iteration {next_iter}: generated {len(hyps)} validated hypotheses",
            ),
        }

    def validate_hypotheses(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "validate_hypotheses", "running")
        hyps = state.get("current_hypotheses") or []
        return {
            "current_node": "validate_hypotheses",
            "events_log": _event("validate_hypotheses", f"Approved {len(hyps)} hypotheses for experimentation"),
        }

    def experimentation_agent_node(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "experimentation_agent", "experimenting")
        budget = dict(state.get("remaining_budget") or {})
        exp_left = int(budget.get("experiments_left", 5))
        hyps = state.get("current_hypotheses") or []
        results = run_experimentation_agent(
            incident_id=state["incident_id"],
            hypotheses=hyps,
            iteration=state.get("iteration_number", 1),
            remaining_experiments=exp_left,
            profile=state.get("profile", "lightweight"),
            phase4_dir=phase4_dir,
            experiments_dir=experiments_dir,
            acceptance_cfg=state.get("acceptance_criteria"),
            partitions=partitions,
            chroma_dir=chroma_dir,
        )
        executed_cnt = sum(1 for r in results if r.get("experiment_id") != "SKIPPED")
        budget["experiments_left"] = max(0, exp_left - executed_cnt)
        return {
            "current_node": "experimentation_agent",
            "remaining_budget": budget,
            "experimental_results": results,
            "events_log": _event("experimentation_agent", f"Completed {executed_cnt} ML experiments"),
        }

    def aggregate_experiment_results(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "aggregate_experiment_results", "running")
        all_res = state.get("experimental_results") or []
        return {
            "current_node": "aggregate_experiment_results",
            "events_log": _event("aggregate_experiment_results", f"Total accumulated experiments={len(all_res)}"),
        }

    def evaluate_candidates(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "evaluate_candidates", "evaluating")
        all_res = state.get("experimental_results") or []
        best: dict[str, Any] | None = None
        for r in all_res:
            if not r.get("feasible", False):
                continue
            if r.get("status") != "completed_feasible_improved":
                continue
            if best is None:
                best = r
                continue
            r_score = (
                r["metric_differences"]["recall_delta"],
                r["metric_differences"]["pr_auc_delta"],
                -r["candidate_metrics"]["operational_cost_eur"],
            )
            b_score = (
                best["metric_differences"]["recall_delta"],
                best["metric_differences"]["pr_auc_delta"],
                -best["candidate_metrics"]["operational_cost_eur"],
            )
            if r_score > b_score:
                best = r

        return {
            "current_node": "evaluate_candidates",
            "best_candidate": best,
            "events_log": _event(
                "evaluate_candidates",
                f"Best feasible candidate={best.get('candidate_model_id') if best else 'None'}",
            ),
        }

    def independent_validation_node(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "independent_validation", "validating")
        best = state["best_candidate"]
        assert best is not None
        val_report = run_independent_holdout_validation(
            candidate_model_id=best["candidate_model_id"],
            candidate_artifact_path=best["artifact_path"],
            profile=state.get("profile", "lightweight"),
            phase4_dir=phase4_dir,
            acceptance_cfg=state.get("acceptance_criteria"),
            holdout_df=holdout_df,
        )
        return {
            "current_node": "independent_validation",
            "validation_status": val_report,
            "events_log": _event(
                "independent_validation",
                f"Holdout validation passed={val_report['passed']}",
                {"failures": val_report["failures"]},
            ),
        }

    def human_approval_node(state: InvestigationState) -> dict[str, Any]:
        best = state["best_candidate"]
        assert best is not None
        model_id = best["candidate_model_id"]
        _sync_investigation_db(state, "human_approval", "awaiting_approval")

        if state.get("auto_approve", False):
            approval = register_human_approval(
                model_id=model_id,
                decision="approved",
                reviewer="automated_demo_reviewer",
                comments="Approved in deterministic end-to-end verification mode",
                incident_id=state["incident_id"],
            )
        elif state.get("approval_status") and state["approval_status"].get("decision") in {"approved", "rejected"}:
            approval = state["approval_status"]
        else:
            human_response = interrupt(
                {
                    "incident_id": state["incident_id"],
                    "candidate_model_id": model_id,
                    "candidate_model_version": best.get("candidate_model_version"),
                    "validation_summary": state.get("validation_status"),
                    "message": "Human approval required before simulated model activation.",
                }
            )
            decision = str((human_response or {}).get("decision", "rejected"))
            reviewer = str((human_response or {}).get("reviewer", "human_operator"))
            comments = str((human_response or {}).get("comments", ""))
            approval = register_human_approval(
                model_id=model_id,
                decision=decision,
                reviewer=reviewer,
                comments=comments,
                incident_id=state["incident_id"],
            )

        return {
            "current_node": "human_approval",
            "approval_status": approval,
            "events_log": _event("human_approval", f"Human decision: {approval['decision']}"),
        }

    def activate_model_node(state: InvestigationState) -> dict[str, Any]:
        _sync_investigation_db(state, "activate_model", "activating")
        best = state["best_candidate"]
        assert best is not None
        act_res = activate_validated_model(
            model_id=best["candidate_model_id"],
            validation_report=state.get("validation_status"),
            phase4_dir=phase4_dir,
        )
        return {
            "current_node": "activate_model",
            "events_log": _event(
                "activate_model",
                f"Simulated activation complete for {act_res['activated_model_version']}",
                act_res,
            ),
        }

    def generate_final_report(state: InvestigationState) -> dict[str, Any]:
        best = state.get("best_candidate")
        val = state.get("validation_status") or {}
        app_st = state.get("approval_status") or {}
        final_status = (
            "completed_model_activated"
            if app_st.get("decision") == "approved" and val.get("passed", False)
            else "completed_retained_champion"
        )
        _sync_investigation_db(state, "generate_final_report", final_status)
        report = {
            "incident_id": state["incident_id"],
            "workflow_status": final_status,
            "iterations_executed": state.get("iteration_number", 0),
            "experiments_executed": len(state.get("experimental_results") or []),
            "best_candidate_model_id": best.get("candidate_model_id") if best else None,
            "independent_validation_passed": val.get("passed"),
            "human_approval_decision": app_st.get("decision"),
            "llm_usage": {
                "calls": gateway.usage.calls,
                "prompt_tokens": gateway.usage.prompt_tokens,
                "completion_tokens": gateway.usage.completion_tokens,
                "estimated_cost_usd": round(gateway.usage.estimated_cost_usd, 6),
            },
        }
        return {
            "current_node": "generate_final_report",
            "workflow_status": final_status,
            "final_report": report,
            "events_log": _event("generate_final_report", f"Workflow finished: {final_status}"),
        }

    builder = StateGraph(InvestigationState)
    builder.add_node("receive_alert", receive_alert)
    builder.add_node("validate_alert", validate_alert)
    builder.add_node("diagnostic_agent", diagnostic_agent_node)
    builder.add_node("validate_diagnosis", validate_diagnosis)
    builder.add_node("research_agent", research_agent_node)
    builder.add_node("validate_hypotheses", validate_hypotheses)
    builder.add_node("experimentation_agent", experimentation_agent_node)
    builder.add_node("aggregate_experiment_results", aggregate_experiment_results)
    builder.add_node("evaluate_candidates", evaluate_candidates)
    builder.add_node("independent_validation", independent_validation_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("activate_model", activate_model_node)
    builder.add_node("generate_final_report", generate_final_report)

    builder.add_edge(START, "receive_alert")
    builder.add_edge("receive_alert", "validate_alert")
    builder.add_edge("validate_alert", "diagnostic_agent")
    builder.add_edge("diagnostic_agent", "validate_diagnosis")
    builder.add_conditional_edges(
        "validate_diagnosis",
        route_after_diagnosis,
        {"research_agent": "research_agent", "generate_final_report": "generate_final_report"},
    )
    builder.add_edge("research_agent", "validate_hypotheses")
    builder.add_conditional_edges(
        "validate_hypotheses",
        route_after_hypothesis_validation,
        {
            "experimentation_agent": "experimentation_agent",
            "research_agent": "research_agent",
            "generate_final_report": "generate_final_report",
        },
    )
    builder.add_edge("experimentation_agent", "aggregate_experiment_results")
    builder.add_edge("aggregate_experiment_results", "evaluate_candidates")
    builder.add_conditional_edges(
        "evaluate_candidates",
        route_after_candidate_evaluation,
        {
            "independent_validation": "independent_validation",
            "research_agent": "research_agent",
            "generate_final_report": "generate_final_report",
        },
    )
    builder.add_conditional_edges(
        "independent_validation",
        route_after_independent_validation,
        {"human_approval": "human_approval", "generate_final_report": "generate_final_report"},
    )
    builder.add_conditional_edges(
        "human_approval",
        route_after_human_approval,
        {"activate_model": "activate_model", "generate_final_report": "generate_final_report"},
    )
    builder.add_edge("activate_model", "generate_final_report")
    builder.add_edge("generate_final_report", END)

    checkpointer = create_sqlite_checkpointer(checkpoints_db)
    return builder.compile(checkpointer=checkpointer)
