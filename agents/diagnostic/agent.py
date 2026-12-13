"""Agent 1: Diagnostic Agent for investigating model degradation on real data."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

import pandas as pd

from agents.llm_gateway import LLMGateway
from agents.prompts.system_prompts import DIAGNOSTIC_SYSTEM_PROMPT
from agents.tools.diagnostic_tools import DiagnosticToolbox
from backend import database as db_mod
from backend.models import AgentRun, DiagnosticReport, ToolCall
from experimentation.configurations import DiagnosticReportOut
from fraud_engine.inference.predictor import FraudPredictor
from guardrails.validators import sanitize_untrusted_text
from knowledge_base.ingestion import ingest_dynamic_record

RECALL_DEGRADATION_TOLERANCE = 0.02
SEGMENT_DEGRADATION_TOLERANCE = 0.05
OPERATIONAL_FPR_TARGET = 0.01
HARD_FPR_CAP = 0.02
MIN_MATURE_LABELS = 50


def _log_agent_and_tools(
    incident_id: str,
    agent_name: str,
    node_name: str,
    tool_trace: list[dict[str, Any]],
    llm_meta: dict[str, Any],
    duration_sec: float,
    summary: str,
) -> None:
    db_mod.init_db()
    run_id = f"RUN_{uuid.uuid4().hex[:10]}"
    with db_mod.SessionLocal() as db:
        db.add(
            AgentRun(
                run_id=run_id,
                incident_id=incident_id,
                agent_name=agent_name,
                node_name=node_name,
                status="completed",
                prompt_tokens=int(llm_meta.get("prompt_tokens", 0)),
                completion_tokens=int(llm_meta.get("completion_tokens", 0)),
                estimated_cost_usd=float(llm_meta.get("cost_usd", 0.0)),
                duration_sec=round(duration_sec, 3),
                summary=summary[:1000],
            )
        )
        for tc in tool_trace:
            db.add(
                ToolCall(
                    call_id=f"TC_{uuid.uuid4().hex[:10]}",
                    run_id=run_id,
                    tool_name=tc["tool"],
                    arguments=tc.get("args", {}),
                    status="ok",
                    output_summary="completed",
                )
            )
        db.commit()


def run_diagnostic_agent(
    incident_id: str,
    alert: dict[str, Any],
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    predictor: FraudPredictor,
    llm_gateway: LLMGateway | None = None,
    chroma_dir: str = "artifacts/chroma_db",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Diagnostic Agent tools and produce a structured, evidence-grounded report."""
    t0 = time.perf_counter()
    gateway = llm_gateway or LLMGateway()
    toolbox = DiagnosticToolbox(reference_df=reference_df, current_df=current_df, predictor=predictor)

    cur_metrics = toolbox.get_model_metrics()
    hist_metrics = toolbox.get_historical_metrics()
    drift = toolbox.calculate_feature_drift()
    subtypes = toolbox.analyse_fraud_subtypes()
    segments = toolbox.analyse_customer_segments()
    fn_analysis = toolbox.analyse_false_negatives()
    fp_analysis = toolbox.analyse_false_positives()
    bene_patterns = toolbox.analyse_beneficiary_patterns()
    acct_beh = toolbox.analyse_account_behaviour()
    comp_cmp = toolbox.compare_model_components()
    feat_imp = toolbox.get_feature_importance()
    label_avail = toolbox.check_label_availability()
    prev_incidents = toolbox.retrieve_previous_incidents()
    cm = toolbox.get_confusion_matrix()

    drifted_features = [
        f["feature_name"] for f in drift["feature_reports"] if f["severity"] != "normal"
    ]

    evidence_bundle = {
        "alert": alert,
        "baseline_metrics": hist_metrics,
        "current_metrics": cur_metrics,
        "confusion_matrix": cm,
        "drift_diagnosis": drift["overall_diagnosis"],
        "drifted_features": drifted_features,
        "fraud_subtypes": subtypes,
        "customer_segments": segments,
        "false_negatives": fn_analysis,
        "false_positives": fp_analysis,
        "beneficiary_patterns": bene_patterns,
        "account_behaviour": acct_beh,
        "component_comparison": comp_cmp,
        "top_features": feat_imp[:5],
        "label_availability": label_avail,
        "previous_incidents_count": len(prev_incidents),
        "operational_policy": {
            "target_fpr": OPERATIONAL_FPR_TARGET,
            "hard_fpr_cap": HARD_FPR_CAP,
            "min_mature_labels": MIN_MATURE_LABELS,
        },
    }

    def _deterministic_diagnosis() -> DiagnosticReportOut:
        mature_count = int(label_avail.get("mature", 0))
        pending_count = int(label_avail.get("pending", 0))
        ref_rec_raw = hist_metrics.get("recall")
        cur_rec_raw = cur_metrics.get("recall")
        ref_rec = float(ref_rec_raw) if ref_rec_raw is not None else None
        cur_rec = float(cur_rec_raw) if cur_rec_raw is not None else None
        cur_fpr = float(cur_metrics.get("false_positive_rate", 0.0) or 0.0)

        ref_thresh = hist_metrics.get("threshold")
        cur_thresh = cur_metrics.get("threshold")
        thresh_note = ""
        if ref_thresh is None and cur_thresh is not None:
            thresh_note = (
                f" Baseline threshold was not logged while current scoring used threshold={cur_thresh:.6f}; "
                "recall differences may partially reflect operating threshold differences."
            )
        elif ref_thresh is not None and cur_thresh is not None and abs(float(ref_thresh) - float(cur_thresh)) > 1e-6:
            thresh_note = (
                f" Operating threshold changed from {float(ref_thresh):.6f} (baseline) to {float(cur_thresh):.6f} (current)."
            )

        # Case 1: Delayed / immature labels — detect covariate drift but defer supervised conclusions
        if mature_count < MIN_MATURE_LABELS or cur_rec is None:
            confirmed = [
                f"Label maturity insufficient for supervised performance conclusions (mature={mature_count}, pending={pending_count}, minimum required={MIN_MATURE_LABELS}).",
                f"Unsupervised covariate drift detected on features: {drifted_features or ['none']}; drift status={drift['overall_diagnosis']}.",
            ]
            suspected = [
                "Input feature distribution shifted before fraud labels matured; unconfirmed transactions must not be treated as confirmed genuine.",
            ]
            return DiagnosticReportOut(
                incident_id=incident_id,
                alert_type=str(alert.get("alert_type", "pending_label_drift")),
                severity=str(alert.get("severity", "medium")),
                baseline_performance=hist_metrics,
                current_performance=cur_metrics,
                affected_segments=["overall"],
                relevant_fraud_categories=["pending_confirmation"],
                detected_drift=drifted_features,
                confirmed_findings=confirmed,
                suspected_causes=suspected,
                evidence_references=[
                    "tool:check_label_availability",
                    "tool:calculate_feature_drift",
                ],
                label_availability=label_avail,
                uncertainty=(
                    f"{pending_count} transfers have pending fraud confirmations; supervised recall/precision "
                    "conclusions and retraining are deferred until sufficient labels mature."
                ),
                research_objective=(
                    "Defer supervised model retraining due to immature/pending fraud labels; continue monitoring "
                    f"unsupervised feature drift ({', '.join(drifted_features or ['none'])}) until >= {MIN_MATURE_LABELS} labels mature."
                ),
                sufficient_evidence=False,
            )

        # Identify segments and subtypes with genuine >= 5pp recall drop
        degraded_segs: list[str] = []
        for seg_name, seg_vals in segments.items():
            seg_rec = seg_vals.get("recall")
            if seg_rec is not None and ref_rec is not None and (ref_rec - float(seg_rec)) >= SEGMENT_DEGRADATION_TOLERANCE:
                degraded_segs.append(f"persona:{seg_name}")

        degraded_cats: list[str] = []
        subtype_summaries: list[str] = []
        ref_sub = subtypes.get("reference", {})
        cur_sub = subtypes.get("current", {})
        for ft, cur_v in cur_sub.items():
            cur_ft_rec = cur_v.get("recall")
            ref_v = ref_sub.get(ft, {})
            ref_ft_rec = ref_v.get("recall", ref_rec)
            cur_ft_cnt = cur_v.get("count", cur_v.get("total", cur_v.get("fraud_count", "n/a")))
            if cur_ft_rec is not None and ref_ft_rec is not None:
                if float(cur_ft_rec) < float(ref_ft_rec) - SEGMENT_DEGRADATION_TOLERANCE:
                    degraded_cats.append(ft)
                if ft in fn_analysis.get("by_fraud_type", {}) or ft in degraded_cats:
                    subtype_summaries.append(
                        f"{ft}: ref_recall={float(ref_ft_rec):.3f} -> cur_recall={float(cur_ft_rec):.3f} (n={cur_ft_cnt})"
                    )

        recall_delta = round(cur_rec - ref_rec, 4) if ref_rec is not None else 0.0
        overall_recall_degraded = (ref_rec is not None) and ((ref_rec - cur_rec) >= RECALL_DEGRADATION_TOLERANCE)
        fpr_breached = cur_fpr > OPERATIONAL_FPR_TARGET
        drift_status = str(drift.get("overall_diagnosis", "unknown"))

        confirmed_degradation = (
            overall_recall_degraded
            or fpr_breached
            or bool(degraded_segs)
            or bool(degraded_cats)
            or ("degradation" in drift_status and "no_confirmed_degradation" not in drift_status)
        )

        affected_segs = degraded_segs if degraded_segs else ["overall"]
        fn_types = list(fn_analysis.get("by_fraud_type", {}).keys())
        relevant_cats = degraded_cats if degraded_cats else (fn_types or ["none_degraded"])

        ref_new_bene = float(bene_patterns.get("ref_fraud_new_bene_rate", 0.0) or 0.0)
        cur_new_bene = float(bene_patterns.get("cur_fraud_new_bene_rate", 0.0) or 0.0)

        subtype_context = f" Subtype recalls: {'; '.join(subtype_summaries)}." if subtype_summaries else ""
        confirmed = [
            (
                f"Overall recall moved from {ref_rec:.4f} (validation) to {cur_rec:.4f} (current, delta={recall_delta:+.4f}); "
                f"current FPR={cur_fpr:.5f} (operational target <= {OPERATIONAL_FPR_TARGET:.2%}, hard cap <= {HARD_FPR_CAP:.2%}).{thresh_note}"
            ),
            f"False negatives count={fn_analysis.get('false_negative_count', 0)}, missed by type={fn_analysis.get('by_fraud_type', {})}.{subtype_context}",
            f"Drifted features: {drifted_features or ['none']}; drift classification={drift_status} (data/covariate drift is tracked separately from confirmed performance degradation).",
        ]

        if confirmed_degradation:
            suspected = [
                "Confirmed recall degradation suggests emerging fraud pattern shifts or decision boundary miscalibration on mature labels.",
                f"Fraudulent new-beneficiary rate shifted from {ref_new_bene:.3f} to {cur_new_bene:.3f}.",
            ]
            objective = (
                f"Recover confirmed fraud detection degradation on {', '.join(relevant_cats)} "
                f"({', '.join(affected_segs)}) while keeping FPR <= {OPERATIONAL_FPR_TARGET:.1%} "
                f"(hard ceiling <= {HARD_FPR_CAP:.1%}) and review workload within limits."
            )
            uncertainty = (
                "Suspected causes reflect statistical associations on mature labels; controlled ML "
                "experiments and independent validation are required before any candidate promotion."
            )
        else:
            suspected = [
                "Observed covariate/feature drift without confirmed overall or segment recall degradation; residual false negatives warrant targeted inspection rather than blind retraining.",
                f"Fraudulent new-beneficiary rate shifted from {ref_new_bene:.3f} to {cur_new_bene:.3f}.",
            ]
            objective = (
                f"Conduct preventive shadow investigation for covariate drift on {', '.join(drifted_features or ['monitored features'])} "
                f"and inspect residual false negatives ({', '.join(fn_types or ['none'])}) without unnecessary champion churn "
                f"(FPR target <= {OPERATIONAL_FPR_TARGET:.1%}, hard ceiling <= {HARD_FPR_CAP:.1%})."
            )
            uncertainty = (
                "No confirmed performance degradation was observed on mature labels (data drift alone does not prove concept drift); "
                "retain the active champion unless a shadow candidate demonstrates statistically justified improvement."
            )

        sufficient = mature_count >= MIN_MATURE_LABELS and (
            confirmed_degradation
            or int(cur_metrics.get("fraud_count", 0)) >= 5
            or len(drifted_features) > 0
        )

        return DiagnosticReportOut(
            incident_id=incident_id,
            alert_type=str(alert.get("alert_type", "monitoring_degradation")),
            severity=str(alert.get("severity", "high" if confirmed_degradation else "medium")),
            baseline_performance=hist_metrics,
            current_performance=cur_metrics,
            affected_segments=affected_segs,
            relevant_fraud_categories=relevant_cats,
            detected_drift=drifted_features,
            confirmed_findings=confirmed,
            suspected_causes=suspected,
            evidence_references=[
                "tool:get_model_metrics",
                "tool:get_historical_metrics",
                "tool:calculate_feature_drift",
                "tool:analyse_fraud_subtypes",
                "tool:analyse_false_negatives",
                "tool:check_label_availability",
            ],
            label_availability=label_avail,
            uncertainty=uncertainty,
            research_objective=objective,
            sufficient_evidence=sufficient,
        )

    user_prompt = sanitize_untrusted_text(
        f"Investigate monitoring incident {incident_id} using this verified tool evidence.\n"
        "Strict diagnostic rules:\n"
        "1. Distinguish covariate/data drift from confirmed performance/concept degradation.\n"
        "2. Do NOT write a 'recover recall' objective if overall and segment/subtype recall have not degraded; "
        "frame data-drift-only cases as preventive shadow investigation.\n"
        "3. If mature labels < 50 or recall is unavailable, defer supervised retraining and set sufficient_evidence=false.\n"
        "4. Explicitly note any threshold mismatch between baseline_metrics and current_metrics.\n"
        f"{json.dumps(evidence_bundle, indent=2)}"
    )
    report_obj, llm_meta = gateway.generate_structured(
        system_prompt=DIAGNOSTIC_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        schema_cls=DiagnosticReportOut,
        mock_builder=_deterministic_diagnosis,
    )
    report_dict = report_obj.model_dump()
    duration = time.perf_counter() - t0

    db_mod.init_db()
    with db_mod.SessionLocal() as db:
        db.add(
            DiagnosticReport(
                report_id=f"DIAG_{uuid.uuid4().hex[:10]}",
                incident_id=incident_id,
                severity=report_dict["severity"],
                affected_segments=report_dict["affected_segments"],
                confirmed_findings=report_dict["confirmed_findings"],
                suspected_causes=report_dict["suspected_causes"],
                research_objective=report_dict["research_objective"],
                full_payload=report_dict,
            )
        )
        db.commit()

    _log_agent_and_tools(
        incident_id=incident_id,
        agent_name="diagnostic_agent",
        node_name="diagnostic_agent",
        tool_trace=toolbox.tool_trace,
        llm_meta=llm_meta,
        duration_sec=duration,
        summary=report_dict["research_objective"],
    )

    try:
        ingest_dynamic_record(
            record_id=f"diag_{incident_id}",
            text=f"Diagnostic Report {incident_id}: {report_dict['research_objective']}\nFindings: {report_dict['confirmed_findings']}",
            doc_type="diagnostic_report",
            topic="historical_memory",
            chroma_dir=chroma_dir,
        )
    except Exception:
        pass

    return report_dict, llm_meta