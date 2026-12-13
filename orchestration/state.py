"""Shared LangGraph InvestigationState with reducers (Section 25)."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class InvestigationState(TypedDict, total=False):
    """Persistent shared state across all 13 LangGraph orchestration nodes."""

    incident_id: str
    profile: str
    monitoring_alert: dict[str, Any]
    diagnostic_report: dict[str, Any]
    research_objective: str
    retrieved_evidence: list[str]
    current_hypotheses: list[dict[str, Any]]
    historical_hypotheses: Annotated[list[dict[str, Any]], operator.add]
    experimental_results: Annotated[list[dict[str, Any]], operator.add]
    best_candidate: dict[str, Any] | None
    iteration_number: int
    remaining_budget: dict[str, Any]
    acceptance_criteria: dict[str, Any]
    validation_status: dict[str, Any] | None
    approval_status: dict[str, Any] | None
    workflow_status: str
    current_node: str
    auto_approve: bool
    cancelled: bool
    events_log: Annotated[list[dict[str, Any]], operator.add]
    error_records: Annotated[list[str], operator.add]
    final_report: dict[str, Any] | None
