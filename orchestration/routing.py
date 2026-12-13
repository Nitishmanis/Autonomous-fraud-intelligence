"""Conditional routing functions for the LangGraph autonomous investigation workflow."""

from __future__ import annotations

from orchestration.state import InvestigationState


def route_after_diagnosis(state: InvestigationState) -> str:
    """Route to Research Agent if diagnostic evidence is sufficient, else terminate safely."""
    if state.get("cancelled"):
        return "generate_final_report"
    diag = state.get("diagnostic_report") or {}
    if diag.get("sufficient_evidence", False):
        return "research_agent"
    return "generate_final_report"


def route_after_hypothesis_validation(state: InvestigationState) -> str:
    """Route valid hypotheses to Experimentation Agent, or retry/terminate within budget."""
    if state.get("cancelled"):
        return "generate_final_report"
    hyps = state.get("current_hypotheses") or []
    if hyps:
        return "experimentation_agent"
    budget = state.get("remaining_budget") or {}
    if budget.get("iterations_left", 0) > 0 and budget.get("experiments_left", 0) > 0:
        return "research_agent"
    return "generate_final_report"


def route_after_candidate_evaluation(state: InvestigationState) -> str:
    """Decide whether to validate candidate, iterate research, or terminate safely."""
    if state.get("cancelled"):
        return "generate_final_report"

    best = state.get("best_candidate")
    acc = state.get("acceptance_criteria") or {}
    min_rec_gain = float(acc.get("min_recall_improvement", 0.01))

    if best is not None:
        rec_delta = float(best.get("metric_differences", {}).get("recall_delta", 0.0))
        if rec_delta >= min_rec_gain and best.get("feasible", False):
            return "independent_validation"

    budget = state.get("remaining_budget") or {}
    if budget.get("iterations_left", 0) > 0 and budget.get("experiments_left", 0) > 0:
        return "research_agent"

    # Budget exhausted: if a feasible improving candidate exists, still validate it; else terminate
    if best is not None and best.get("feasible", False):
        return "independent_validation"
    return "generate_final_report"


def route_after_independent_validation(state: InvestigationState) -> str:
    """Proceed to human approval only if independent holdout validation passed."""
    if state.get("cancelled"):
        return "generate_final_report"
    val = state.get("validation_status") or {}
    if val.get("passed", False):
        return "human_approval"
    return "generate_final_report"


def route_after_human_approval(state: InvestigationState) -> str:
    """Activate exact validated candidate only on explicit approval."""
    approval = state.get("approval_status") or {}
    if approval.get("decision") == "approved":
        return "activate_model"
    return "generate_final_report"
