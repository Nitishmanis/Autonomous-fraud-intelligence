"""End-to-end Phase 5 runner: Chronological Replay, Delayed Labels, Drift & Alerting."""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from backend.database import SessionLocal, init_db
from backend.models import Alert, DriftReport, MonitoringMetric
from data_engineering.preprocessing import ExecutionProfile
from fraud_engine.inference.predictor import FraudPredictor
from monitoring.alerts import AlertConfig, MonitoringAlertEngine
from monitoring.delayed_labels import (
    apply_simulated_label_delays,
    materialize_labels_as_of,
)
from monitoring.drift import analyze_window_drift
from monitoring.performance import evaluate_monitoring_window
from simulation.scenarios import execute_scenario

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_phase5(
    profile: ExecutionProfile = "lightweight",
    phase45_cfg_path: str | Path = "configs/phase4_5.yaml",
    window_size: int | None = None,
    run_scenario5: bool = True,
) -> dict[str, Any]:
    """Replay monitoring stream chronologically, track delayed-label metrics, drift & alerts."""
    c45 = yaml.safe_load(Path(phase45_cfg_path).read_text(encoding="utf-8"))
    mon_cfg = c45["monitoring"]
    dl_cfg = c45["delayed_labels"]

    win_sz = int(window_size or mon_cfg["window_size_txns"])
    graph_dir = Path(c45["paths"]["features_dir"]) / f"graph_{profile}"
    p4_dir = Path(c45["paths"]["phase4_artifacts_dir"])
    p5_dir = Path(c45["paths"]["phase5_artifacts_dir"])
    p5_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_parquet(graph_dir / "validation.parquet")
    mon_df = pd.read_parquet(graph_dir / "monitoring.parquet")

    predictor = FraudPredictor.from_artifacts(p4_dir)
    threshold = predictor.decision_engine.thresholds.operating_alert_threshold

    scored_ref = predictor.predict_precomputed_df(val_df)
    scored_mon = predictor.predict_precomputed_df(mon_df)

    # Validation reference baselines (recall + calibrated tail-disagreement rate)
    ref_recall = float(
        (
            (scored_ref["is_fraud"].to_numpy() == 1)
            & (scored_ref["fraud_probability"].to_numpy() >= threshold)
        ).sum()
        / max(int((scored_ref["is_fraud"] == 1).sum()), 1)
    )
    baseline_tail_disagree = float(
        np.mean(
            (scored_ref["tabular_probability"].to_numpy(dtype=float) >= threshold)
            != (scored_ref["anomaly_score"].to_numpy(dtype=float) >= 0.99)
        )
    )

    # Apply simulated delayed labels across monitoring stream
    flagged = scored_mon["fraud_probability"].to_numpy() >= threshold
    delayed_mon = apply_simulated_label_delays(
        scored_mon,
        flagged_mask=flagged,
        flagged_fraud_delay_hours=dl_cfg["flagged_fraud_delay_hours"],
        missed_fraud_delay_hours=dl_cfg["missed_fraud_delay_hours"],
        genuine_confirmation_delay_hours=dl_cfg["genuine_confirmation_delay_hours"],
    )

    alert_engine = MonitoringAlertEngine(
        AlertConfig(
            min_mature_samples=mon_cfg["min_mature_samples"],
            min_mature_frauds=mon_cfg["min_mature_frauds"],
            cooldown_windows=mon_cfg["cooldown_windows"],
            recall_drop_warning=mon_cfg["recall_drop_warning"],
            recall_drop_critical=mon_cfg["recall_drop_critical"],
            max_permitted_fpr=mon_cfg["max_permitted_fpr"],
            max_review_workload_per_10k=mon_cfg["max_review_workload_per_10k"],
            component_disagreement_threshold=mon_cfg["component_disagreement_threshold"],
        )
    )

    init_db()
    window_summaries: list[dict[str, Any]] = []
    all_alerts: list[dict[str, Any]] = []

    with SessionLocal() as db:
        # Mark prior open alerts as superseded so repeated runs preserve history without duplicates
        db.query(Alert).filter(Alert.status == "open").update({Alert.status: "superseded"})

        n_total = len(delayed_mon)
        n_windows = max(1, (n_total + win_sz - 1) // win_sz)

        for w_idx in range(n_windows):
            start_i = w_idx * win_sz
            end_i = min((w_idx + 1) * win_sz, n_total)
            w_df = delayed_mon.iloc[start_i:end_i].copy()
            if w_df.empty:
                continue

            w_id = f"MON_W{w_idx + 1:02d}"
            w_start = pd.to_datetime(w_df["timestamp"]).min()
            w_end = pd.to_datetime(w_df["timestamp"]).max()
            as_of = w_end + pd.Timedelta(hours=72)
            w_mat = materialize_labels_as_of(w_df, as_of_timestamp=as_of)

            perf = evaluate_monitoring_window(
                w_mat,
                threshold=threshold,
                review_capacity_per_10k=c45["risk_decision"]["max_review_capacity_per_10k"],
                min_mature_samples=mon_cfg["min_mature_samples"],
            )

            overall = perf.get("overall_metrics") or {}
            pos_count = int(overall.get("positive_labels", 0))
            cur_recall = overall.get("recall")
            perf_degraded = bool(
                cur_recall is not None
                and pos_count >= int(mon_cfg["min_mature_frauds"])
                and (ref_recall - float(cur_recall)) >= float(mon_cfg["recall_drop_warning"])
            )

            drift = analyze_window_drift(
                reference_df=scored_ref,
                current_df=w_mat,
                psi_warning=mon_cfg["psi_warning_threshold"],
                psi_critical=mon_cfg["psi_critical_threshold"],
                ks_pvalue_threshold=mon_cfg["ks_pvalue_threshold"],
                js_warning=mon_cfg["js_warning_threshold"],
                performance_degraded=perf_degraded,
            )

            win_alerts = alert_engine.evaluate_window(
                window_id=w_id,
                window_idx=w_idx,
                baseline_metrics={
                    "recall": ref_recall,
                    "operating_threshold": threshold,
                    "baseline_tail_disagreement_rate": baseline_tail_disagree,
                },
                perf_report=perf,
                drift_report=drift,
                window_df=w_mat,
            )
            all_alerts.extend(win_alerts)

            # Merge exact confusion matrix into operational_metrics so all UI numbers share one source
            cm = overall.get("confusion_matrix") or {}
            op_payload = dict(perf.get("banking_metrics") or {})
            if cm:
                tp = int(cm.get("tp", 0))
                fp = int(cm.get("fp", 0))
                fn = int(cm.get("fn", 0))
                tn = int(cm.get("tn", 0))
                op_payload.update(
                    {
                        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
                        "confirmed_frauds": tp + fn,
                        "detected_frauds": tp,
                        "missed_frauds": fn,
                        "false_positives": fp,
                        "true_negatives": tn,
                        "mature_txns_evaluated": tp + fp + fn + tn,
                        "total_window_txns": int(len(w_mat)),
                        "operating_threshold": round(float(threshold), 6),
                    }
                )

            db.add(
                MonitoringMetric(
                    metric_id=f"MET_{uuid.uuid4().hex[:10]}",
                    window_id=w_id,
                    model_version=predictor.model_version,
                    window_start=w_start.to_pydatetime(),
                    window_end=w_end.to_pydatetime(),
                    segment_name="overall",
                    transactions_processed=len(w_mat),
                    mature_sample_count=perf["maturity_summary"]["mature_count"],
                    precision=overall.get("precision"),
                    recall=overall.get("recall"),
                    f1_score=overall.get("f1_score"),
                    false_positive_rate=overall.get("false_positive_rate"),
                    average_precision=overall.get("average_precision"),
                    roc_auc=overall.get("roc_auc"),
                    brier_score=overall.get("brier_score"),
                    operational_metrics=op_payload if op_payload else None,
                )
            )
            for seg_name, seg_m in perf.get("segments", {}).items():
                db.add(
                    MonitoringMetric(
                        metric_id=f"MET_{uuid.uuid4().hex[:10]}",
                        window_id=w_id,
                        model_version=predictor.model_version,
                        window_start=w_start.to_pydatetime(),
                        window_end=w_end.to_pydatetime(),
                        segment_name=seg_name,
                        transactions_processed=seg_m["transactions_processed"],
                        mature_sample_count=seg_m["transactions_processed"],
                        precision=seg_m["precision"],
                        recall=seg_m["recall"],
                        f1_score=seg_m["f1_score"],
                        false_positive_rate=seg_m["false_positive_rate"],
                        average_precision=seg_m["average_precision"],
                        roc_auc=seg_m["roc_auc"],
                        brier_score=seg_m["brier_score"],
                    )
                )

            for f_rep in drift["feature_reports"]:
                db.add(
                    DriftReport(
                        drift_id=f"DRF_{uuid.uuid4().hex[:10]}",
                        window_id=w_id,
                        feature_name=f_rep["feature_name"],
                        drift_category=f_rep["drift_category"],
                        psi=f_rep["psi"],
                        ks_statistic=f_rep["ks_statistic"],
                        ks_pvalue=f_rep["ks_pvalue"],
                        wasserstein_distance=f_rep["wasserstein_distance"],
                        js_divergence=f_rep["js_divergence"],
                        severity=f_rep["severity"],
                        details=drift["label_drift_details"],
                    )
                )

            for a in win_alerts:
                db.add(
                    Alert(
                        alert_id=f"ALT_{uuid.uuid4().hex[:10]}",
                        window_id=a["window_id"],
                        alert_type=a["alert_type"],
                        severity=a["severity"],
                        affected_segment=a["affected_segment"],
                        summary=a["summary"],
                        evidence=a["evidence"],
                        status="open",
                    )
                )

            window_summaries.append(
                {
                    "window_id": w_id,
                    "window_start": w_start.isoformat(),
                    "window_end": w_end.isoformat(),
                    "maturity": perf["maturity_summary"],
                    "overall_metrics": perf.get("overall_metrics"),
                    "banking_metrics": perf.get("banking_metrics"),
                    "fraud_types": perf.get("fraud_types"),
                    "drift_diagnosis": drift["overall_diagnosis"],
                    "alerts": win_alerts,
                }
            )

        scenario5_result = None
        if run_scenario5:
            scenario5_result = execute_scenario(
                scenario_id="emerging_fraud_distribution_shift",
                profile=profile,
                phase4_dir=p4_dir,
                features_dir=c45["paths"]["features_dir"],
                simulations_dir=c45["paths"]["simulations_dir"],
            )
            for a in scenario5_result.get("alerts_triggered", []):
                db.add(
                    Alert(
                        alert_id=f"ALT_{uuid.uuid4().hex[:10]}",
                        window_id=a["window_id"],
                        alert_type=a["alert_type"],
                        severity=a["severity"],
                        affected_segment=a["affected_segment"],
                        summary=a["summary"],
                        evidence=a["evidence"],
                        status="open",
                    )
                )

        db.commit()

    results = {
        "profile": profile,
        "reference_validation_recall": round(ref_recall, 6),
        "baseline_tail_disagreement_rate": round(baseline_tail_disagree, 6),
        "operating_threshold": threshold,
        "overall_summary": {
            "windows_evaluated": len(window_summaries),
            "replay_alerts_count": len(all_alerts),
            "scenario5_alerts_count": (
                len(scenario5_result.get("alerts_triggered", [])) if scenario5_result else 0
            ),
        },
        "window_summaries": window_summaries,
        "scenario5_controlled_drift": scenario5_result,
    }
    out_json = p5_dir / "phase5_monitoring_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Phase 5 monitoring complete. Results saved to %s", out_json)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5: Continuous Monitoring & Drift")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    parser.add_argument("--skip-scenario5", action="store_true")
    args = parser.parse_args()
    run_phase5(profile=args.profile, run_scenario5=not args.skip_scenario5)


if __name__ == "__main__":
    main()