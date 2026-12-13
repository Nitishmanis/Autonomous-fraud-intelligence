"""Deterministic monitoring alert generation with cooldowns and calibrated disagreement checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class AlertConfig:
    """Configurable thresholds and cooldown rules for monitoring alerts."""

    min_mature_samples: int = 200
    min_mature_frauds: int = 10
    cooldown_windows: int = 2
    recall_drop_warning: float = 0.08
    recall_drop_critical: float = 0.15
    max_permitted_fpr: float = 0.02
    max_review_workload_per_10k: float = 180.0
    component_disagreement_threshold: float = 0.45
    anomaly_tail_threshold: float = 0.99
    tail_disagreement_elevation_threshold: float = 0.05


class MonitoringAlertEngine:
    """Generates deduplicated, severity-classified monitoring alerts."""

    def __init__(self, config: AlertConfig | None = None) -> None:
        self.config = config or AlertConfig()
        self._last_fired_window_idx: dict[str, int] = {}

    def _can_fire(self, dedup_key: str, window_idx: int) -> bool:
        last = self._last_fired_window_idx.get(dedup_key)
        if last is not None and (window_idx - last) <= self.config.cooldown_windows:
            return False
        self._last_fired_window_idx[dedup_key] = window_idx
        return True

    def evaluate_window(
        self,
        window_id: str,
        window_idx: int,
        baseline_metrics: dict[str, Any],
        perf_report: dict[str, Any],
        drift_report: dict[str, Any],
        window_df: pd.DataFrame,
    ) -> list[dict[str, Any]]:
        """Evaluate all deterministic alert conditions on a monitoring window."""
        alerts: list[dict[str, Any]] = []

        # 1. Feature drift alert (works even before labels mature)
        critical_feats = [
            f for f in drift_report["feature_reports"] if f["severity"] == "critical"
        ]
        if critical_feats and self._can_fire("critical_feature_drift", window_idx):
            alerts.append(
                {
                    "window_id": window_id,
                    "alert_type": "significant_feature_drift",
                    "severity": "high",
                    "affected_segment": "overall",
                    "summary": (
                        f"Critical statistical drift detected on {[f['feature_name'] for f in critical_feats]}"
                    ),
                    "evidence": {"critical_features": critical_feats},
                }
            )

        # 2. Tail-aligned component disagreement alert (XGBoost flag vs top-1% IForest anomaly tail)
        # Compares comparable decision tails rather than raw probability vs uniform percentile.
        if (
            "tabular_probability" in window_df.columns
            and "anomaly_score" in window_df.columns
            and len(window_df) >= 100
        ):
            tab_p = window_df["tabular_probability"].to_numpy(dtype=float)
            anom_s = window_df["anomaly_score"].to_numpy(dtype=float)
            op_thr = float(baseline_metrics.get("operating_threshold", 0.15))
            anom_thr = float(
                baseline_metrics.get("anomaly_tail_threshold", self.config.anomaly_tail_threshold)
            )
            tail_disagree_rate = float(np.mean((tab_p >= op_thr) != (anom_s >= anom_thr)))
            ref_tail_disagree = baseline_metrics.get("baseline_tail_disagreement_rate")
            if ref_tail_disagree is not None:
                is_abnormal = (
                    (tail_disagree_rate - float(ref_tail_disagree))
                    >= self.config.tail_disagreement_elevation_threshold
                    and tail_disagree_rate >= 0.05
                )
            else:
                is_abnormal = tail_disagree_rate >= 0.08

            if is_abnormal and self._can_fire("component_disagreement", window_idx):
                base_txt = (
                    f" vs baseline {float(ref_tail_disagree):.2%}"
                    if ref_tail_disagree is not None
                    else ""
                )
                alerts.append(
                    {
                        "window_id": window_id,
                        "alert_type": "component_disagreement",
                        "severity": "medium",
                        "affected_segment": "overall",
                        "summary": (
                            f"Elevated tail-decision disagreement between tabular and anomaly components "
                            f"({tail_disagree_rate:.2%}{base_txt})"
                        ),
                        "evidence": {
                            "tail_disagreement_rate": round(tail_disagree_rate, 4),
                            "baseline_tail_disagreement_rate": (
                                round(float(ref_tail_disagree), 4)
                                if ref_tail_disagree is not None
                                else None
                            ),
                            "tabular_threshold": op_thr,
                            "anomaly_tail_threshold": anom_thr,
                        },
                    }
                )

        if not perf_report.get("sufficient_mature_labels", False):
            return alerts

        overall = perf_report["overall_metrics"]
        banking = perf_report["banking_metrics"]
        mature_cnt = int(overall["transactions_processed"])
        mature_frauds = int(overall["positive_labels"])

        # 3. Manual review workload surge
        workload = float(banking["manual_verification_workload_per_10k"])
        if workload > self.config.max_review_workload_per_10k and self._can_fire(
            "workload_surge", window_idx
        ):
            alerts.append(
                {
                    "window_id": window_id,
                    "alert_type": "review_workload_surge",
                    "severity": "high",
                    "affected_segment": "overall",
                    "summary": (
                        f"Alert workload ({workload:.1f}/10k) exceeded limit "
                        f"({self.config.max_review_workload_per_10k:.1f}/10k)"
                    ),
                    "evidence": {"workload_per_10k": workload},
                }
            )

        # 4. FPR limit breach (assessable whenever mature negatives exist, even if 0 frauds)
        cur_fpr = overall.get("false_positive_rate")
        if (
            cur_fpr is not None
            and mature_cnt >= self.config.min_mature_samples
            and float(cur_fpr) > self.config.max_permitted_fpr
            and self._can_fire("fpr_breach", window_idx)
        ):
            alerts.append(
                {
                    "window_id": window_id,
                    "alert_type": "false_positive_rate_breach",
                    "severity": "high",
                    "affected_segment": "overall",
                    "summary": (
                        f"FPR ({float(cur_fpr):.4f}) exceeded permitted limit "
                        f"({self.config.max_permitted_fpr:.4f})"
                    ),
                    "evidence": {"false_positive_rate": float(cur_fpr)},
                }
            )

        # Recall degradation strictly requires minimum confirmed fraud count & defined recall
        cur_recall = overall.get("recall")
        if (
            cur_recall is None
            or mature_cnt < self.config.min_mature_samples
            or mature_frauds < self.config.min_mature_frauds
        ):
            return alerts

        # 5. Overall recall drop vs reference baseline
        ref_recall = float(baseline_metrics.get("recall", 0.0))
        recall_drop = ref_recall - float(cur_recall)
        if recall_drop >= self.config.recall_drop_warning and self._can_fire(
            "overall_recall_drop", window_idx
        ):
            sev = "critical" if recall_drop >= self.config.recall_drop_critical else "high"
            alerts.append(
                {
                    "window_id": window_id,
                    "alert_type": "recall_degradation",
                    "severity": sev,
                    "affected_segment": "overall",
                    "summary": (
                        f"Confirmed fraud recall dropped from {ref_recall:.3f} to {float(cur_recall):.3f} "
                        f"(delta={-recall_drop:+.3f}, n_frauds={mature_frauds})"
                    ),
                    "evidence": {
                        "baseline_recall": ref_recall,
                        "current_recall": float(cur_recall),
                        "mature_frauds": mature_frauds,
                    },
                }
            )

        # 6. Segment-level & subtype-level recall degradation
        sb_seg = perf_report.get("segments", {}).get("segment_persona_group:small_business")
        if sb_seg and sb_seg.get("positive_labels", 0) >= 5 and sb_seg.get("recall") is not None:
            if (ref_recall - float(sb_seg["recall"])) >= self.config.recall_drop_warning and self._can_fire(
                "small_business_degradation", window_idx
            ):
                alerts.append(
                    {
                        "window_id": window_id,
                        "alert_type": "segment_degradation",
                        "severity": "high",
                        "affected_segment": "small_business",
                        "summary": f"Small-business fraud recall declined to {float(sb_seg['recall']):.3f}",
                        "evidence": sb_seg,
                    }
                )

        inv_seg = perf_report.get("fraud_types", {}).get("invoice")
        if inv_seg and inv_seg.get("count", 0) >= 5 and inv_seg.get("recall") is not None:
            if (ref_recall - float(inv_seg["recall"])) >= self.config.recall_drop_warning and self._can_fire(
                "invoice_fraud_degradation", window_idx
            ):
                alerts.append(
                    {
                        "window_id": window_id,
                        "alert_type": "fraud_subtype_degradation",
                        "severity": "high",
                        "affected_segment": "fraud_type:invoice",
                        "summary": f"Invoice fraud recall deteriorated to {float(inv_seg['recall']):.3f}",
                        "evidence": inv_seg,
                    }
                )

        return alerts