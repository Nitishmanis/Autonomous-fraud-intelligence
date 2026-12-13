"""End-to-end Phase 10 runner: Splits Audit, ML, RAG, Agent, Experiment B & Measured 4-Regime Benchmarks."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from evaluation.ablation_and_e2e import (
    collect_ml_and_shortcut_ablations,
    compute_dataset_distribution_report,
    run_emerging_typology_adaptation_experiment,
    run_end_to_end_baseline_comparison,
    run_multi_scenario_adaptation_benchmark,
)
from evaluation.agent_eval import (
    evaluate_diagnostic_agent,
    evaluate_experimentation_agent,
    evaluate_research_agent,
)
from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    compute_strict_recall_at_fpr,
)
from evaluation.rag_eval import evaluate_rag_retrieval
from fraud_engine.calibration.calibrator import compute_ece, compute_reliability_bins
from fraud_engine.inference.decision_engine import CostModelConfig, compute_operational_cost

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _find_latest_investigation_json(
    p68_dir: str | Path = "artifacts/phase6_8",
) -> Path | None:
    d = Path(p68_dir)
    if not d.exists():
        return None
    files = sorted(d.glob("investigation_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _evaluate_on_untouched_final_test(
    profile: str = "lightweight",
    features_dir: str | Path = "data/features",
    phase4_bundle_path: str | Path = "artifacts/phase4/phase4_active_bundle.joblib",
) -> dict[str, Any]:
    """Evaluate active champion once on holdout_test using strictly frozen validation thresholds."""
    bundle_p = Path(phase4_bundle_path)
    if not bundle_p.exists():
        return {"status": "skipped", "reason": f"Active bundle not found at {bundle_p}"}

    graph_dir = Path(features_dir) / f"graph_{profile}"
    test_path = None
    for candidate_name in ("holdout_test.parquet", "test.parquet", "final_test.parquet"):
        p = graph_dir / candidate_name
        if p.exists():
            test_path = p
            break
    if test_path is None:
        return {"status": "skipped", "reason": f"No untouched test parquet found in {graph_dir}"}

    test_df = pd.read_parquet(test_path)
    if {"timestamp", "transaction_id"}.issubset(test_df.columns):
        test_df = test_df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
            drop=True
        )

    bundle = joblib.load(bundle_p)
    feat_cols = bundle["feature_columns"]
    X_test = bundle["preprocessor"].transform(test_df[feat_cols])
    xgb_p = bundle["xgb_model"].predict_proba(X_test)[:, 1]
    anom_p = (
        test_df["anomaly_score"].to_numpy(dtype=float)
        if "anomaly_score" in test_df.columns
        else np.zeros(len(test_df), dtype=float)
    )
    raw_p = bundle["ensemble_scorer"].score(xgb_p, anom_p)
    cal_p = bundle["calibrator"].transform(raw_p)

    y_test = test_df["is_fraud"].to_numpy(dtype=int)
    amt_test = test_df["amount"].to_numpy(dtype=float)

    op_thresh = float(bundle["decision_engine"].thresholds.operating_alert_threshold)
    frozen_1pct_thresh = float(bundle.get("validation_1pct_fpr_threshold", op_thresh))

    op_metrics = compute_classification_and_banking_metrics(
        y_true=y_test,
        y_prob=cal_p,
        threshold=op_thresh,
        amounts=amt_test,
    )
    frozen_1pct_metrics = compute_classification_and_banking_metrics(
        y_true=y_test,
        y_prob=cal_p,
        threshold=frozen_1pct_thresh,
        amounts=amt_test,
    )
    cost_report = compute_operational_cost(
        y_true=y_test,
        y_prob=cal_p,
        amounts=amt_test,
        threshold=op_thresh,
        cost_cfg=CostModelConfig(),
    )
    retro_strict_1pct = compute_strict_recall_at_fpr(y_test, cal_p, target_fpr=0.01)

    hist_prev = float(bundle.get("historical_train_prevalence", 0.0024))
    oracle_prev = float(np.mean(y_test)) if len(y_test) else 0.0
    hist_brier = float(brier_score_loss(y_test, np.full(len(y_test), hist_prev))) if len(y_test) else 0.0
    oracle_brier = float(brier_score_loss(y_test, np.full(len(y_test), oracle_prev))) if len(y_test) else 0.0
    cal_brier = float(brier_score_loss(y_test, cal_p)) if len(y_test) else 0.0

    per_type: dict[str, dict[str, Any]] = {}
    if "fraud_type" in test_df.columns:
        f_df = test_df.loc[test_df["is_fraud"] == 1, ["fraud_type", "amount"]].copy()
        if not f_df.empty:
            f_df["detected"] = (cal_p[y_test == 1] >= op_thresh).astype(int)
            for ft, grp in f_df.groupby("fraud_type", observed=True):
                cnt = int(len(grp))
                det = int(grp["detected"].sum())
                per_type[str(ft)] = {
                    "count": cnt,
                    "detected": det,
                    "missed": cnt - det,
                    "recall": round(float(det / max(cnt, 1)), 6),
                    "detected_eur": round(float(grp.loc[grp["detected"] == 1, "amount"].sum()), 2),
                    "missed_eur": round(float(grp.loc[grp["detected"] == 0, "amount"].sum()), 2),
                }

    return {
        "status": "completed",
        "test_split_path": str(test_path),
        "model_version": str(bundle.get("model_version", "unknown")),
        "selected_base_model": str(bundle.get("selected_base_model", "unknown")),
        "operating_threshold_frozen_from_val": round(op_thresh, 6),
        "threshold_1pct_fpr_frozen_from_val": round(frozen_1pct_thresh, 6),
        "transactions": int(len(test_df)),
        "fraud_count": int((y_test == 1).sum()),
        "time_range": {
            "start": str(test_df["timestamp"].min()) if "timestamp" in test_df.columns else None,
            "end": str(test_df["timestamp"].max()) if "timestamp" in test_df.columns else None,
        },
        "operating_threshold_metrics": op_metrics,
        "frozen_val_1pct_threshold_metrics": frozen_1pct_metrics,
        "retrospective_strict_recall_at_1pct_fpr": retro_strict_1pct,
        "operational_cost_report": cost_report,
        "calibration_on_test": {
            "brier_score": round(cal_brier, 6),
            "deployable_historical_prevalence_brier": round(hist_brier, 6),
            "historical_train_prevalence": round(hist_prev, 6),
            "oracle_test_prevalence_brier_reference": round(oracle_brier, 6),
            "ece": round(float(compute_ece(y_test, cal_p, n_bins=10)), 6),
            "reliability_bins": compute_reliability_bins(y_test, cal_p, n_bins=10),
        },
        "per_fraud_type": per_type,
        "note": (
            "Static Phase 4 champion was trained on Jan-Jun (100% romance) and validated on Jul-Aug "
            "(100% romance). It retains high recall on romance scams in Nov-Dec while missing unseen "
            "Dec 10-31 typologies (CEO/invoice/impersonation). See Experiment B for adaptation recovery "
            "and operational feasibility constraints on strictly disjoint untouched accounts."
        ),
    }


def run_phase10(
    profile: str = "lightweight",
    chroma_dir: str = "artifacts/chroma_db",
    output_dir: str = "artifacts/phase10",
    run_e2e_comparison: bool = True,
) -> dict[str, Any]:
    """Run all Phase 10 evaluations and persist JSON + Markdown summary reports."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    dataset_audit = compute_dataset_distribution_report(profile=profile)
    ml_ablations = collect_ml_and_shortcut_ablations()

    rag_eval = evaluate_rag_retrieval(top_k=3, chroma_dir=chroma_dir)
    rag_eval["methodology"] = {
        "corpus": "8 curated banking APP fraud & ML markdown documents (25 chunks); dynamic incident/experiment logs excluded",
        "num_benchmark_queries": rag_eval["num_queries"],
        "top_k": rag_eval["top_k"],
        "ground_truth_protocol": "Explicit domain-authored query-to-source_id mappings in evaluation/rag_eval.py",
    }

    latest_inv = _find_latest_investigation_json()
    agent_eval: dict[str, Any] = {"note": "Run orchestration.phase6_8_runner first for live agent trace."}
    if latest_inv is not None:
        inv_data = json.loads(latest_inv.read_text(encoding="utf-8"))
        diag = inv_data.get("diagnostic_report") or {}
        hyps = inv_data.get("historical_hypotheses") or []
        exps = inv_data.get("experimental_results") or []
        best = inv_data.get("best_candidate")
        evidence = set(inv_data.get("retrieved_evidence") or []) | {
            f"diag_{inv_data.get('incident_id')}",
            "diagnostic_report",
        }
        agent_eval = {
            "source_investigation": str(latest_inv),
            "diagnostic_agent": evaluate_diagnostic_agent(diag),
            "research_agent": evaluate_research_agent(hyps, known_evidence_ids=evidence),
            "experimentation_agent": evaluate_experimentation_agent(exps, best_candidate=best),
        }

    e2e_comp: dict[str, Any] = {}
    exp_b_res: dict[str, Any] = {}
    multi_scen: dict[str, Any] = {}
    if run_e2e_comparison and Path("artifacts/phase4/phase4_active_bundle.joblib").exists():
        e2e_comp = run_end_to_end_baseline_comparison(
            profile=profile,
            investigation_json_path=latest_inv,
        )
        exp_b_res = run_emerging_typology_adaptation_experiment(
            profile=profile,
            chroma_dir=chroma_dir,
        )
        multi_scen = run_multi_scenario_adaptation_benchmark(
            profile=profile,
            experiment_b_result=exp_b_res,
        )

    final_test_eval = _evaluate_on_untouched_final_test(profile=profile)

    report = {
        "profile": profile,
        "dataset_distribution_audit": dataset_audit,
        "ml_and_shortcut_ablations": ml_ablations,
        "rag_evaluation": rag_eval,
        "agent_evaluation": agent_eval,
        "end_to_end_comparison": e2e_comp,
        "experiment_b_emerging_typology_adaptation": exp_b_res,
        "multi_scenario_benchmark": multi_scen,
        "untouched_final_test_evaluation": final_test_eval,
    }
    json_out = out_path / "phase10_evaluation_report.json"
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Phase 10 Comprehensive Evaluation Report",
        "",
        "## 0. Chronological Dataset Split & Fraud-Category Audit",
        "| Split | Date Range | Total | Genuine | Romance | CEO | Invoice | Impersonation |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dataset_audit.get("splits", []):
        dr = f"{str(row['start_timestamp'])[:10]} .. {str(row['end_timestamp'])[:10]}"
        md_lines.append(
            f"| {row['split']} | {dr} | {row['total_transactions']:,} | {row['genuine']:,} | "
            f"{row['romance']} | {row['ceo']} | {row['invoice']} | {row['impersonation']} |"
        )

    md_lines.extend(
        [
            "",
            "## 1. RAG Retrieval Benchmark",
            f"- Queries evaluated: `{rag_eval['num_queries']}` (top_k=`{rag_eval['top_k']}`, curated static corpus)",
            f"- Mean Precision@K: `{rag_eval['mean_precision_at_k']}`",
            f"- Mean Recall@K: `{rag_eval['mean_recall_at_k']}`",
            f"- Mean Reciprocal Rank (MRR): `{rag_eval['mean_reciprocal_rank']}`",
            "",
            "## 2. ML Progression & Ablations (Validation Split)",
            "| Stage | PR-AUC | Recall | Actual FPR |",
            "|---|---:|---:|---:|",
        ]
    )
    for m in ml_ablations.get("models", []):
        md_lines.append(
            f"| {m['name']} | {m.get('average_precision')} | {m.get('recall')} | {m.get('false_positive_rate')} |"
        )

    if exp_b_res.get("status") == "completed":
        w = exp_b_res["window_design"]
        md_lines.extend(
            [
                "",
                "## 3. Experiment B: Emerging December Typology Adaptation (Disjoint Accounts, Future Dec 22-31 Test)",
                f"- Disjoint accounts: `{exp_b_res['provenance']['disjoint_accounts']}` (overlap with original holdout: `0`)",
                f"- Future test (`Dec 22-31`): `{w['future_test_rows']:,}` txns, `{w['future_test_frauds']}` frauds (`{w['future_test_typology_counts']}`)",
                f"- Note: {exp_b_res['sample_size_and_capacity_note']}",
                "| Baseline | Recall | FPR | Alerts/10k | PR-AUC | Recall@120/10k | Retro Rec@<=1%FPR | Cost (EUR) | Governance Flag |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for label, key in [
            ("1. Fixed Champion", "1_fixed_champion"),
            ("1b. Prob Recalibration & Threshold (No Retrain)", "1b_threshold_only_recalibration"),
            ("2. Conventional Retrain", "2_conventional_automatic_retraining"),
            ("3. Single-Agent", "3_single_agent_adaptation"),
            (f"4. 3-Agent LangGraph ({exp_b_res['4_three_agent_langgraph_workflow']['selected_strategy']})", "4_three_agent_langgraph_workflow"),
        ]:
            m = exp_b_res[key]["future_test_metrics"]
            feas = m["operational_feasibility"]
            cap_rec = feas["capacity_capped_evaluation"]["recall_at_capacity"]
            retro_rec = m["strict_recall_at_1pct_fpr"]["recall_at_target_fpr"]
            md_lines.append(
                f"| {label} | {m['recall']:.4f} | {m['false_positive_rate']:.5f} | {feas['alerts_per_10k_txns']:.1f} | "
                f"{m['average_precision']:.4f} | {cap_rec:.4f} | {retro_rec:.4f} | €{m['operational_cost_eur']:,.2f} | {feas['governance_flag']} |"
            )

    if multi_scen.get("scenarios"):
        md_lines.extend(
            [
                "",
                "## 4. Measured Multi-Scenario Comparative Matrix (4 Governed Baselines x 4 Regimes)",
                "| Operational Regime | Fixed Champion | Conventional Retrain (Governed) | Single-Agent | 3-Agent LangGraph |",
                "|---|---|---|---|---|",
            ]
        )
        for s in multi_scen["scenarios"]:
            md_lines.append(
                f"| {s['regime']} | {s['1_fixed_champion']['summary']} | {s['2_conventional_retraining']['summary']} | "
                f"{s['3_single_agent']['summary']} | {s['4_three_agent_langgraph']['summary']} |"
            )

    if final_test_eval.get("status") == "completed":
        tm = final_test_eval["operating_threshold_metrics"]
        rs = final_test_eval["retrospective_strict_recall_at_1pct_fpr"]
        tc = final_test_eval["calibration_on_test"]
        md_lines.extend(
            [
                "",
                "## 5. Original Holdout Test Evaluation (Static Model, Frozen Validation Thresholds)",
                f"- Split: `{final_test_eval['test_split_path']}` (`{final_test_eval['transactions']:,}` txns, `{final_test_eval['fraud_count']}` frauds)",
                f"- Active Model: `{final_test_eval['model_version']}` (`{final_test_eval['selected_base_model']}`, frozen op threshold=`{final_test_eval['operating_threshold_frozen_from_val']}`)",
                f"- Operating Metrics: PR-AUC=`{tm.get('average_precision')}`, Recall=`{tm.get('recall')}`, Precision=`{tm.get('precision')}`, FPR=`{tm.get('false_positive_rate')}`",
                f"- Retrospective Strict Recall @ FPR <= 1%: `{rs['recall_at_target_fpr']}` (Actual FPR=`{rs['actual_fpr']}`)",
                f"- Calibration on Test: Brier=`{tc['brier_score']}` (Deployable Historical Prev Brier=`{tc['deployable_historical_prevalence_brier']}`, Oracle Ref=`{tc['oracle_test_prevalence_brier_reference']}`), ECE=`{tc['ece']}`",
            ]
        )

    (out_path / "phase10_evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Phase 10 evaluation report written to %s", json_out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 10 Comprehensive Evaluation")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    parser.add_argument("--skip-e2e", action="store_true")
    args = parser.parse_args()
    run_phase10(profile=args.profile, run_e2e_comparison=not args.skip_e2e)


if __name__ == "__main__":
    main()