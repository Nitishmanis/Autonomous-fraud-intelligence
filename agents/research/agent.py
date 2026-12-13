"""Agent 2: Research Agent generating grounded, testable fraud improvement hypotheses."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from agents.diagnostic.agent import _log_agent_and_tools
from agents.llm_gateway import LLMGateway
from agents.prompts.system_prompts import RESEARCH_SYSTEM_PROMPT
from agents.tools.research_tools import ResearchToolbox
from backend import database as db_mod
from backend.models import Hypothesis, ResearchReport
from experimentation.configurations import (
    ExperimentConfigSpec,
    HypothesisBatchOut,
    HypothesisSpec,
)
from guardrails.validators import sanitize_untrusted_text

OPERATIONAL_TARGET_FPR = 0.01
HARD_FPR_CAP = 0.02


def _format_rag_snippet(hits: list[dict[str, Any]], max_items: int = 2) -> str:
    """Build a concise, human-readable RAG citation summary for persisted rationales."""
    parts: list[str] = []
    for h in hits[:max_items]:
        sid = h.get("source_id", "unknown")
        title = h.get("title", sid)
        excerpt = " ".join(str(h.get("content", "")).split())[:140]
        parts.append(f"[{sid}: {title}] \"{excerpt}...\"")
    return "; ".join(parts) if parts else "No external RAG passages returned."


def run_research_agent(
    incident_id: str,
    diagnostic_report: dict[str, Any],
    iteration: int,
    prior_experiment_results: list[dict[str, Any]] | None = None,
    historical_hypotheses: list[dict[str, Any]] | None = None,
    llm_gateway: LLMGateway | None = None,
    chroma_dir: str = "artifacts/chroma_db",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retrieve RAG evidence + SQL history and generate up to 5 validated hypotheses."""
    t0 = time.perf_counter()
    gateway = llm_gateway or LLMGateway()
    toolbox = ResearchToolbox(chroma_dir=chroma_dir)

    objective = str(diagnostic_report.get("research_objective", "Investigate APP fraud risk model"))
    cats = " ".join(diagnostic_report.get("relevant_fraud_categories", []))
    rag_docs = toolbox.retrieve_research_documents(f"{objective} {cats}", top_k=4)
    banking_ctx = toolbox.retrieve_banking_context()
    exp_history = toolbox.retrieve_experiment_history(limit=8)
    avail_features = toolbox.get_available_features()
    current_cfg = toolbox.get_current_model_configuration()
    constraints = toolbox.get_experiment_constraints()
    prev_hyps = toolbox.compare_previous_hypotheses(incident_id)

    all_hits = rag_docs + banking_ctx
    prior_exp_ids = {
        str(r["experiment_id"])
        for r in (prior_experiment_results or [])
        if r.get("experiment_id")
    }
    known_evidence_ids = (
        {h["source_id"] for h in all_hits}
        | prior_exp_ids
        | {f"diag_{incident_id}", "diagnostic_report"}
    )
    cited_sources = sorted({h["source_id"] for h in all_hits})[:4] or ["02_invoice_fraud_and_bec_typologies"]
    rag_citation_text = _format_rag_snippet(all_hits, max_items=2)
    evidence_details = [
        {
            "source_id": h.get("source_id", ""),
            "title": h.get("title", ""),
            "excerpt": " ".join(str(h.get("content", "")).split())[:240],
        }
        for h in all_hits[:6]
    ]

    existing_sigs: set[str] = set()
    for h in historical_hypotheses or []:
        cfg = h.get("experimental_config") or {}
        existing_sigs.add(
            f"{h.get('proposed_strategy')}::{sorted((cfg.get('hyperparameters') or {}).items())}::{cfg.get('operation')}"
        )

    is_preventive = "preventive shadow" in objective.lower()

    def _deterministic_research() -> HypothesisBatchOut:
        mode_prefix = (
            "Preventive shadow check (no confirmed degradation): "
            if is_preventive
            else "Degradation recovery intervention: "
        )
        if iteration == 1:
            candidates = [
                HypothesisSpec(
                    hypothesis_id=f"HYP_{incident_id}_IT{iteration}_01",
                    proposed_strategy="retrain_xgboost_with_recent_mature_labels",
                    technical_rationale=(
                        f"{mode_prefix}Retraining XGBoost on historical train plus recent mature adaptation labels "
                        f"tests whether updated decision boundaries improve ranking under recent drift. "
                        f"RAG Evidence: {rag_citation_text}"
                    ),
                    supporting_evidence=cited_sources[:2],
                    required_features=[
                        "amount",
                        "log_amount",
                        "acct_txn_count_7d",
                        "amount_to_acct_mean_ratio",
                        "calc_is_new_beneficiary",
                    ],
                    experimental_config=ExperimentConfigSpec(
                        operation="retrain_recent_mature",
                        train_source="train_plus_recent_mature",
                        hyperparameters={"n_estimators": 320, "max_depth": 5, "learning_rate": 0.05},
                        target_fpr=OPERATIONAL_TARGET_FPR,
                    ),
                    expected_outcome="Hypothesis: improves recall or lowers cost at FPR <= 1.0% (hard cap <= 2.0%).",
                    potential_limitations="May increase variance if recent mature fraud sample size is small.",
                ),
                HypothesisSpec(
                    hypothesis_id=f"HYP_{incident_id}_IT{iteration}_02",
                    proposed_strategy="increase_class_weight_and_regularization",
                    technical_rationale=(
                        f"{mode_prefix}Increasing scale_pos_weight multiplier to 1.8x with stronger L2 regularization "
                        f"elevates sensitivity to minority APP fraud subtypes ({cats or 'all'}). "
                        f"RAG Evidence: {rag_citation_text}"
                    ),
                    supporting_evidence=cited_sources[:2],
                    required_features=["amount", "acct_amount_zscore", "bene_prev_payments_from_acct"],
                    experimental_config=ExperimentConfigSpec(
                        operation="adjust_class_weight",
                        train_source="train_plus_recent_mature",
                        hyperparameters={
                            "n_estimators": 320,
                            "max_depth": 4,
                            "learning_rate": 0.04,
                            "reg_lambda": 3.0,
                            "scale_pos_weight_multiplier": 1.8,
                        },
                        target_fpr=OPERATIONAL_TARGET_FPR,
                    ),
                    expected_outcome="Hypothesis: improves recall on minority fraud subtypes at FPR <= 1.0%.",
                    potential_limitations="Higher positive weighting can raise false positives if threshold is not re-optimized.",
                ),
                HypothesisSpec(
                    hypothesis_id=f"HYP_{incident_id}_IT{iteration}_03",
                    proposed_strategy="cost_sensitive_threshold_recalibration",
                    technical_rationale=(
                        f"{mode_prefix}Recalibrating the operating alert threshold on the recent mature adaptation slice "
                        f"checks whether score-distribution shift alone can be corrected without retraining tree splits. "
                        f"RAG Evidence: {rag_citation_text}"
                    ),
                    supporting_evidence=cited_sources[:2],
                    required_features=["amount", "log_amount"],
                    experimental_config=ExperimentConfigSpec(
                        operation="adjust_threshold",
                        train_source="train_plus_recent_mature",
                        target_fpr=OPERATIONAL_TARGET_FPR,
                    ),
                    expected_outcome="Hypothesis: aligns alert rate and cost at the 1.0% target FPR policy.",
                    potential_limitations="Cannot fix underlying feature ranking if new fraud patterns invert existing splits.",
                ),
                HypothesisSpec(
                    hypothesis_id=f"HYP_{incident_id}_IT{iteration}_04",
                    proposed_strategy="tune_regularized_shallow_xgboost",
                    technical_rationale=(
                        f"{mode_prefix}Shallower trees (max_depth=4, min_child_weight=10) reduce overfitting "
                        f"to historical beneficiary shortcuts under distribution shift. "
                        f"RAG Evidence: {rag_citation_text}"
                    ),
                    supporting_evidence=cited_sources[:2],
                    required_features=["acct_freq_change_7d_vs_30d", "acct_volume_change_7d_vs_30d"],
                    experimental_config=ExperimentConfigSpec(
                        operation="tune_xgboost",
                        train_source="train_plus_recent_mature",
                        hyperparameters={
                            "n_estimators": 350,
                            "max_depth": 4,
                            "min_child_weight": 10,
                            "subsample": 0.8,
                            "colsample_bytree": 0.75,
                            "reg_alpha": 0.5,
                            "reg_lambda": 2.5,
                        },
                        target_fpr=OPERATIONAL_TARGET_FPR,
                    ),
                    expected_outcome="Hypothesis: improves generalization on shifted transfer velocities at FPR <= 1.0%.",
                    potential_limitations="May slightly underfit complex nonlinear interactions if depth is too low.",
                ),
            ]
        else:
            # Iteration 2+: explicitly analyze Iteration 1 outcomes and cite them in rationales
            prior_runs = prior_experiment_results or []
            best_prev = None
            highest_fpr_run = None
            for res in prior_runs:
                cm = res.get("candidate_metrics") or {}
                if res.get("feasible"):
                    if best_prev is None or float(cm.get("recall", 0.0)) > float(
                        (best_prev.get("candidate_metrics") or {}).get("recall", 0.0)
                    ):
                        best_prev = res
                if highest_fpr_run is None or float(cm.get("false_positive_rate", 0.0)) > float(
                    (highest_fpr_run.get("candidate_metrics") or {}).get("false_positive_rate", 0.0)
                ):
                    highest_fpr_run = res

            if best_prev:
                bm = best_prev.get("candidate_metrics") or {}
                best_id = str(best_prev.get("experiment_id", "prior_best"))
                best_rec = float(bm.get("recall", 0.0))
                best_fpr = float(bm.get("false_positive_rate", 0.0))
                best_cost = float(bm.get("operational_cost_eur", 0.0))
                iter1_feedback = (
                    f"Informed by Iteration {iteration - 1} best feasible run {best_id} "
                    f"(recall={best_rec:.4f}, FPR={best_fpr:.5f}, cost=€{best_cost:,.2f})"
                )
                iter2_evidence = [best_id] + cited_sources[:2]
            else:
                iter1_feedback = (
                    f"Informed by Iteration {iteration - 1} ({len(prior_runs)} prior runs, none improved over champion)"
                )
                iter2_evidence = cited_sources[:2]

            # Adapt class weight down if prior class-weighting raised FPR, else test modest increase
            if highest_fpr_run and float(
                (highest_fpr_run.get("candidate_metrics") or {}).get("false_positive_rate", 0.0)
            ) > 0.002:
                base_spw = 1.3
                spw_reason = (
                    f"prior run {highest_fpr_run.get('experiment_id')} elevated FPR to "
                    f"{float((highest_fpr_run.get('candidate_metrics') or {}).get('false_positive_rate', 0.0)):.4f}, "
                    f"so moderating scale_pos_weight_multiplier to {base_spw}"
                )
            else:
                base_spw = 2.0
                spw_reason = f"prior runs remained well under 1.0% FPR, allowing scale_pos_weight_multiplier={base_spw}"

            candidates = [
                HypothesisSpec(
                    hypothesis_id=f"HYP_{incident_id}_IT{iteration}_01",
                    proposed_strategy=f"refined_optuna_xgb_iter_{iteration}",
                    technical_rationale=(
                        f"{iter1_feedback}: executes bounded Optuna TPE hyperparameter search on recent mature data "
                        f"to test whether finer tree/regularization tuning surpasses Iteration {iteration - 1} under FPR <= 1.0%. "
                        f"RAG Evidence: {rag_citation_text}"
                    ),
                    supporting_evidence=iter2_evidence,
                    required_features=["amount", "acct_txn_count_7d", "amount_to_acct_mean_ratio"],
                    experimental_config=ExperimentConfigSpec(
                        operation="optuna_tune_xgboost",
                        train_source="train_plus_recent_mature",
                        target_fpr=OPERATIONAL_TARGET_FPR,
                        random_seed=42 + iteration,
                    ),
                    expected_outcome="Hypothesis: improves recall/PR-AUC or lowers cost vs Iteration 1 at FPR <= 1.0%.",
                    potential_limitations="Higher training runtime due to multi-trial search.",
                ),
                HypothesisSpec(
                    hypothesis_id=f"HYP_{incident_id}_IT{iteration}_02",
                    proposed_strategy=f"refined_weighted_retrain_iter_{iteration}",
                    technical_rationale=(
                        f"{iter1_feedback}: {spw_reason} with column subsampling=0.7 to reduce false-positive cost. "
                        f"RAG Evidence: {rag_citation_text}"
                    ),
                    supporting_evidence=iter2_evidence,
                    required_features=["amount", "acct_freq_change_7d_vs_30d", "bene_prev_payments_from_acct"],
                    experimental_config=ExperimentConfigSpec(
                        operation="adjust_class_weight",
                        train_source="train_plus_recent_mature",
                        hyperparameters={
                            "n_estimators": 360,
                            "max_depth": 5,
                            "learning_rate": 0.04,
                            "colsample_bytree": 0.7,
                            "reg_alpha": 0.3,
                            "reg_lambda": 2.0,
                            "scale_pos_weight_multiplier": base_spw,
                        },
                        target_fpr=OPERATIONAL_TARGET_FPR,
                    ),
                    expected_outcome="Hypothesis: balances recall and false-positive cost within FPR <= 1.0% (hard cap <= 2.0%).",
                    potential_limitations="Requires careful monitoring of alert volume.",
                ),
            ]

        return HypothesisBatchOut(
            research_objective=objective,
            summary=(
                f"Generated {len(candidates)} evidence-grounded hypotheses for iteration {iteration} "
                f"(sources: {', '.join(cited_sources[:3])})."
            ),
            hypotheses=candidates,
        )

    prompt_payload = {
        "incident_id": incident_id,
        "iteration": iteration,
        "diagnostic_report": diagnostic_report,
        "rag_evidence": evidence_details,
        "prior_experiment_results": prior_experiment_results or [],
        "historical_experiment_summary": exp_history[:5],
        "available_features_count": len(avail_features),
        "constraints": constraints,
        "operational_policy": {
            "target_fpr": OPERATIONAL_TARGET_FPR,
            "hard_fpr_cap": HARD_FPR_CAP,
        },
        "current_model_strategy": current_cfg.get("ensemble_selection", {}),
        "previous_hypotheses_count": len(prev_hyps),
    }
    user_prompt = sanitize_untrusted_text(
        "Propose up to 5 validated improvement hypotheses. Cite exact rag_evidence source_ids and, "
        "for iteration >= 2, explicitly explain how prior_experiment_results informed each refinement:\n"
        f"{json.dumps(prompt_payload, indent=2)}"
    )

    batch_out, llm_meta = gateway.generate_structured(
        system_prompt=RESEARCH_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_cls=HypothesisBatchOut,
        mock_builder=_deterministic_research,
    )

    # Deterministic validation & duplicate elimination
    valid_hypotheses: list[dict[str, Any]] = []
    rejected_hypotheses: list[dict[str, Any]] = []
    for h in batch_out.hypotheses[:5]:
        h_dict = h.model_dump()
        check = toolbox.validate_hypothesis_feasibility(
            h_dict,
            known_evidence_ids=known_evidence_ids,
            existing_signatures=existing_sigs,
        )
        if check["valid"]:
            cfg = h_dict["experimental_config"]
            existing_sigs.add(
                f"{h_dict['proposed_strategy']}::{sorted((cfg.get('hyperparameters') or {}).items())}::{cfg.get('operation')}"
            )
            valid_hypotheses.append(h_dict)
        else:
            rejected_hypotheses.append({"hypothesis_id": h_dict["hypothesis_id"], "errors": check["errors"]})

    duration = time.perf_counter() - t0
    db_mod.init_db()
    with db_mod.SessionLocal() as db:
        db.add(
            ResearchReport(
                research_id=f"RES_{uuid.uuid4().hex[:10]}",
                incident_id=incident_id,
                iteration=iteration,
                retrieved_sources=cited_sources,
                summary=f"{batch_out.summary} | RAG: {rag_citation_text}"[:1000],
            )
        )
        for h in valid_hypotheses:
            db.add(
                Hypothesis(
                    hypothesis_id=h["hypothesis_id"],
                    incident_id=incident_id,
                    iteration=iteration,
                    proposed_strategy=h["proposed_strategy"],
                    technical_rationale=h["technical_rationale"],
                    affected_component=h["affected_component"],
                    experimental_config=h["experimental_config"],
                    status="approved_for_experiment",
                )
            )
        db.commit()

    _log_agent_and_tools(
        incident_id=incident_id,
        agent_name="research_agent",
        node_name="research_agent",
        tool_trace=toolbox.tool_trace,
        llm_meta=llm_meta,
        duration_sec=duration,
        summary=batch_out.summary,
    )

    return {
        "research_objective": batch_out.research_objective,
        "summary": batch_out.summary,
        "retrieved_evidence": cited_sources,
        "retrieved_evidence_details": evidence_details,
        "valid_hypotheses": valid_hypotheses,
        "rejected_hypotheses": rejected_hypotheses,
    }, llm_meta