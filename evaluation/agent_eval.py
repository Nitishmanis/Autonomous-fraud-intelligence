"""Deterministic evaluators for Diagnostic, Research, and Experimentation Agents."""

from __future__ import annotations

from typing import Any

from guardrails.validators import (
    DIAGNOSTIC_TOOL_ALLOWLIST,
    validate_experiment_config,
    validate_hypothesis_proposal,
)


def evaluate_diagnostic_agent(
    diagnostic_report: dict[str, Any],
    expected_segments: set[str] | None = None,
    expected_categories: set[str] | None = None,
    tool_trace: list[dict[str, Any]] | None = None,
    latency_sec: float | None = None,
) -> dict[str, Any]:
    """Evaluate Diagnostic Agent segment accuracy, evidence grounding, and tool correctness."""
    segs = set(diagnostic_report.get("affected_segments") or [])
    cats = set(diagnostic_report.get("relevant_fraud_categories") or [])
    findings = diagnostic_report.get("confirmed_findings") or []
    evidence_refs = diagnostic_report.get("evidence_references") or []

    seg_recall = (
        round(len(segs & expected_segments) / max(len(expected_segments), 1), 4)
        if expected_segments
        else (1.0 if segs else 0.0)
    )
    cat_recall = (
        round(len(cats & expected_categories) / max(len(expected_categories), 1), 4)
        if expected_categories
        else (1.0 if cats else 0.0)
    )

    tools_ok = True
    if tool_trace:
        tools_ok = all(t.get("tool") in DIAGNOSTIC_TOOL_ALLOWLIST for t in tool_trace)

    return {
        "segment_identification_recall": seg_recall,
        "fraud_category_recall": cat_recall,
        "has_confirmed_findings": len(findings) > 0,
        "evidence_grounded": len(evidence_refs) > 0,
        "tool_call_allowlist_valid": tools_ok,
        "tool_calls_count": len(tool_trace or []),
        "latency_sec": round(float(latency_sec), 3) if latency_sec is not None else None,
    }


def evaluate_research_agent(
    hypotheses: list[dict[str, Any]],
    known_evidence_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Evaluate Research Agent hypothesis feasibility, citations, diversity, and testability."""
    total = len(hypotheses)
    if total == 0:
        return {
            "hypothesis_count": 0,
            "feasibility_rate": 0.0,
            "citation_validity_rate": 0.0,
            "diversity_ratio": 0.0,
            "testability_rate": 0.0,
        }

    feasible_cnt = 0
    citation_cnt = 0
    testable_cnt = 0
    operations: set[str] = set()
    strategies: set[str] = set()

    for h in hypotheses:
        ok, _ = validate_hypothesis_proposal(h, known_evidence_ids=known_evidence_ids)
        if ok:
            feasible_cnt += 1
        if h.get("supporting_evidence"):
            citation_cnt += 1
        cfg = h.get("experimental_config") or {}
        if cfg.get("operation"):
            testable_cnt += 1
            operations.add(str(cfg["operation"]))
        if h.get("proposed_strategy"):
            strategies.add(str(h["proposed_strategy"]))

    return {
        "hypothesis_count": total,
        "feasibility_rate": round(feasible_cnt / total, 4),
        "citation_validity_rate": round(citation_cnt / total, 4),
        "diversity_ratio": round(len(strategies) / total, 4),
        "unique_operations": sorted(operations),
        "testability_rate": round(testable_cnt / total, 4),
    }


def evaluate_experimentation_agent(
    experiment_results: list[dict[str, Any]],
    best_candidate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Experimentation Agent execution success, constraints, and candidate selection."""
    total = len(experiment_results)
    if total == 0:
        return {
            "experiments_total": 0,
            "execution_success_rate": 0.0,
            "constraint_compliance_rate": 0.0,
            "selected_candidate_feasible": False,
        }

    executed_ok = sum(
        1
        for r in experiment_results
        if str(r.get("status", "")).startswith("completed_")
        and isinstance(r.get("candidate_metrics"), dict)
    )
    feasible_cnt = sum(1 for r in experiment_results if r.get("feasible", False))

    # Verify best_candidate actually achieves the highest recall among feasible improved results
    feasible_improved = [
        r
        for r in experiment_results
        if r.get("feasible", False) and r.get("status") == "completed_feasible_improved"
    ]
    selection_correct = True
    if feasible_improved:
        top_rec = max(r["candidate_metrics"]["recall"] for r in feasible_improved)
        selection_correct = bool(
            best_candidate is not None
            and best_candidate.get("candidate_metrics", {}).get("recall", -1) >= top_rec - 1e-6
        )

    return {
        "experiments_total": total,
        "execution_success_rate": round(executed_ok / total, 4),
        "constraint_compliance_rate": round(feasible_cnt / total, 4),
        "improved_candidates_found": len(feasible_improved),
        "correct_candidate_selection": selection_correct,
    }
