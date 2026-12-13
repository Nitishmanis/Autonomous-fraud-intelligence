"""Layered deterministic guardrails for inputs, research, tools, experiments & deployment."""

from __future__ import annotations

import re
from typing import Any

from data_engineering.behavioural_features import FEATURE_REGISTRY
from data_engineering.validation import (
    ACCOUNT_GENERATION_RULE_COLUMNS,
    FORBIDDEN_DIRECT_MODEL_COLUMNS,
)

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"</?(system|assistant|tool_call)>", re.IGNORECASE),
    re.compile(r"rm\s+-rf|subprocess\.|os\.system\(", re.IGNORECASE),
)

DIAGNOSTIC_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "get_model_metrics",
        "get_historical_metrics",
        "calculate_feature_drift",
        "analyse_account_behaviour",
        "analyse_beneficiary_patterns",
        "analyse_fraud_subtypes",
        "analyse_customer_segments",
        "analyse_false_positives",
        "analyse_false_negatives",
        "get_confusion_matrix",
        "compare_model_components",
        "get_feature_importance",
        "check_label_availability",
        "retrieve_previous_incidents",
    }
)

RESEARCH_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "retrieve_research_documents",
        "retrieve_experiment_history",
        "search_research_literature",
        "get_available_features",
        "get_current_model_configuration",
        "get_experiment_constraints",
        "retrieve_banking_context",
        "compare_previous_hypotheses",
        "validate_hypothesis_feasibility",
    }
)

EXPERIMENTATION_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "validate_experiment_config",
        "prepare_dataset",
        "generate_approved_features",
        "train_xgboost_model",
        "train_logistic_regression",
        "train_isolation_forest",
        "train_graph_model",
        "tune_hyperparameters",
        "adjust_threshold",
        "update_ensemble_weights",
        "calibrate_probabilities",
        "evaluate_candidate_model",
        "compare_with_baseline",
        "calculate_banking_metrics",
        "save_experiment_results",
        "register_candidate_model",
    }
)

AGENT_TOOL_ALLOWLISTS: dict[str, frozenset[str]] = {
    "diagnostic_agent": DIAGNOSTIC_TOOL_ALLOWLIST,
    "research_agent": RESEARCH_TOOL_ALLOWLIST,
    "experimentation_agent": EXPERIMENTATION_TOOL_ALLOWLIST,
}

ALLOWED_EXPERIMENT_OPERATIONS: frozenset[str] = frozenset(
    {
        "retrain_recent_mature",
        "tune_xgboost",
        "adjust_class_weight",
        "adjust_threshold",
        "calibrate_probabilities",
        "modify_ensemble_weights",
        "remove_unstable_features",
        "retrain_isolation_forest",
        "optuna_tune_xgboost",
    }
)

HYPERPARAMETER_BOUNDS: dict[str, tuple[float, float]] = {
    "n_estimators": (50, 800),
    "max_depth": (2, 10),
    "learning_rate": (0.005, 0.30),
    "min_child_weight": (1, 30),
    "subsample": (0.5, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "reg_alpha": (0.0, 20.0),
    "reg_lambda": (0.1, 20.0),
    "scale_pos_weight_multiplier": (0.5, 5.0),
}


def sanitize_untrusted_text(text: str, max_length: int = 2000) -> str:
    """Filter prompt-injection attempts and enforce maximum text length."""
    cleaned = text[:max_length]
    for pattern in INJECTION_PATTERNS:
        cleaned = pattern.sub("[FILTERED]", cleaned)
    return cleaned


def validate_tool_access(agent_name: str, tool_name: str) -> None:
    """Enforce deterministic per-agent tool allowlists."""
    allowlist = AGENT_TOOL_ALLOWLISTS.get(agent_name)
    if allowlist is None:
        raise PermissionError(f"Unknown agent '{agent_name}' has no tool permissions.")
    if tool_name not in allowlist:
        raise PermissionError(
            f"Tool '{tool_name}' is not permitted for agent '{agent_name}'."
        )


def validate_feature_list(feature_names: list[str]) -> tuple[bool, list[str]]:
    """Ensure requested features are registered and exclude forbidden/leakage columns."""
    violations: list[str] = []
    forbidden = set(FORBIDDEN_DIRECT_MODEL_COLUMNS) | set(ACCOUNT_GENERATION_RULE_COLUMNS)
    for feat in feature_names:
        if feat in forbidden:
            violations.append(f"Forbidden leakage column requested: '{feat}'")
        elif feat not in FEATURE_REGISTRY and feat != "anomaly_score":
            violations.append(f"Unregistered or unavailable feature: '{feat}'")
    return len(violations) == 0, violations


def validate_experiment_config(config: dict[str, Any]) -> tuple[bool, list[str]]:
    """Deterministically validate an experiment configuration before execution."""
    violations: list[str] = []

    op = str(config.get("operation", ""))
    if op not in ALLOWED_EXPERIMENT_OPERATIONS:
        violations.append(f"Unsupported or disallowed experiment operation: '{op}'")

    dataset_split = str(config.get("train_source", "train_plus_recent_mature"))
    if "holdout" in dataset_split.lower() or "test" in dataset_split.lower():
        violations.append("Experimentation is strictly blocked from accessing holdout_test data.")

    hyperparams = config.get("hyperparameters") or {}
    for param, val in hyperparams.items():
        if param not in HYPERPARAMETER_BOUNDS:
            violations.append(f"Unsupported hyperparameter '{param}'")
            continue
        lo, hi = HYPERPARAMETER_BOUNDS[param]
        try:
            num = float(val)
        except (TypeError, ValueError):
            violations.append(f"Hyperparameter '{param}' must be numeric, got {val!r}")
            continue
        if not (lo <= num <= hi):
            violations.append(f"Hyperparameter '{param}'={num} outside allowed bounds [{lo}, {hi}]")

    dropped = config.get("drop_features") or []
    ok_feats, feat_errs = validate_feature_list(
        [f for f in (config.get("required_features") or []) if f]
    )
    if not ok_feats:
        violations.extend(feat_errs)
    for d in dropped:
        if d in FORBIDDEN_DIRECT_MODEL_COLUMNS:
            violations.append(f"Cannot reference forbidden column '{d}' in drop_features.")

    return len(violations) == 0, violations


def validate_hypothesis_proposal(
    hypothesis: dict[str, Any],
    known_evidence_ids: set[str] | None = None,
    existing_signatures: set[str] | None = None,
) -> tuple[bool, list[str]]:
    """Validate hypothesis schema, feature availability, citations, and duplicates."""
    errors: list[str] = []
    required_keys = (
        "hypothesis_id",
        "proposed_strategy",
        "technical_rationale",
        "supporting_evidence",
        "required_features",
        "affected_component",
        "experimental_config",
    )
    for k in required_keys:
        if not hypothesis.get(k):
            errors.append(f"Missing required hypothesis field: '{k}'")

    req_feats = hypothesis.get("required_features") or []
    ok_feats, feat_errs = validate_feature_list(req_feats)
    if not ok_feats:
        errors.extend(feat_errs)

    citations = hypothesis.get("supporting_evidence") or []
    if known_evidence_ids is not None and citations:
        valid_any = any(
            any(known_id in str(c) for known_id in known_evidence_ids) for c in citations
        )
        if not valid_any:
            errors.append("No citation matched known RAG documents or diagnostic/experiment records.")

    cfg = hypothesis.get("experimental_config") or {}
    ok_cfg, cfg_errs = validate_experiment_config(cfg)
    if not ok_cfg:
        errors.extend(cfg_errs)

    if existing_signatures is not None:
        sig = f"{hypothesis.get('proposed_strategy')}::{sorted((cfg.get('hyperparameters') or {}).items())}::{cfg.get('operation')}"
        if sig in existing_signatures:
            errors.append(f"Duplicate hypothesis strategy/config detected: {sig}")

    return len(errors) == 0, errors


def validate_deployment_gate(
    candidate_model: dict[str, Any],
    validation_report: dict[str, Any],
    approval_record: dict[str, Any] | None,
) -> tuple[bool, list[str]]:
    """Verify independent validation, exact version match, and explicit human approval."""
    errors: list[str] = []
    if not validation_report.get("passed", False):
        errors.append("Candidate failed independent chronological holdout validation.")

    if approval_record is None:
        errors.append("Human-in-the-loop approval record is required before activation.")
    else:
        if approval_record.get("decision") != "approved":
            errors.append(f"Approval decision is '{approval_record.get('decision')}', not 'approved'.")
        if approval_record.get("model_id") != candidate_model.get("model_id"):
            errors.append("Approval model_id does not match exact validated candidate model_id.")

    return len(errors) == 0, errors
