"""Real-data analytical tools for Agent 1 (Diagnostic Agent)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend import database as db_mod
from backend.models import DiagnosticReport
from fraud_engine.inference.predictor import FraudPredictor
from guardrails.validators import validate_tool_access
from monitoring.drift import analyze_window_drift

MIN_MATURE_LABELS_FOR_DEGRADATION = 50
RECALL_DEGRADATION_TOLERANCE = 0.02


class DiagnosticToolbox:
    """Executes deterministic analytical calculations on real monitoring/dataset records."""

    def __init__(
        self,
        reference_df: pd.DataFrame,
        current_df: pd.DataFrame,
        predictor: FraudPredictor,
    ) -> None:
        self.reference_df = reference_df
        self.current_df = current_df
        self.predictor = predictor
        self.threshold = float(predictor.decision_engine.thresholds.operating_alert_threshold)
        self.scored_ref = predictor.predict_precomputed_df(reference_df)
        self.scored_cur = predictor.predict_precomputed_df(current_df)
        self.tool_trace: list[dict[str, Any]] = []

    def _record(self, tool_name: str, args: dict[str, Any], result: Any) -> Any:
        validate_tool_access("diagnostic_agent", tool_name)
        self.tool_trace.append({"tool": tool_name, "args": args})
        return result

    def _mature_cur(self) -> pd.DataFrame:
        """Return only rows with confirmed/mature fraud labels when maturity metadata exists."""
        if "label_maturity_status" in self.scored_cur.columns:
            return self.scored_cur[self.scored_cur["label_maturity_status"] == "mature"]
        return self.scored_cur

    def _compute_supervised_metrics(self, df: pd.DataFrame) -> dict[str, Any]:
        if df.empty:
            return {
                "fraud_count": 0,
                "recall": None,
                "precision": None,
                "false_positive_rate": None,
            }
        y_true = df["is_fraud"].to_numpy(dtype=int)
        y_prob = df["fraud_probability"].to_numpy(dtype=float)
        y_pred = (y_prob >= self.threshold).astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fraud_count = tp + fn
        genuine_count = fp + tn
        return {
            "fraud_count": int(fraud_count),
            "recall": round(float(tp / fraud_count), 6) if fraud_count > 0 else None,
            "precision": round(float(tp / (tp + fp)), 6) if (tp + fp) > 0 else None,
            "false_positive_rate": round(float(fp / genuine_count), 6) if genuine_count > 0 else None,
        }

    def get_model_metrics(self) -> dict[str, Any]:
        mature_df = self._mature_cur()
        total_cur = int(len(self.scored_cur))
        mature_cnt = int(len(mature_df))
        sup = self._compute_supervised_metrics(mature_df)
        res = {
            "model_version": self.predictor.model_version,
            "threshold": self.threshold,
            "transactions": total_cur,
            "mature_transactions": mature_cnt,
            "pending_transactions": total_cur - mature_cnt,
            "fraud_count": sup["fraud_count"],
            "recall": sup["recall"],
            "precision": sup["precision"],
            "false_positive_rate": sup["false_positive_rate"],
        }
        return self._record("get_model_metrics", {}, res)

    def get_historical_metrics(self) -> dict[str, Any]:
        sup = self._compute_supervised_metrics(self.scored_ref)
        res = {
            "reference_split": "validation",
            "model_version": self.predictor.model_version,
            "threshold": self.threshold,
            "transactions": int(len(self.scored_ref)),
            "fraud_count": sup["fraud_count"],
            "recall": sup["recall"],
            "precision": sup["precision"],
            "false_positive_rate": sup["false_positive_rate"],
        }
        return self._record("get_historical_metrics", {}, res)

    def calculate_feature_drift(self) -> dict[str, Any]:
        mature_df = self._mature_cur()
        ref_sup = self._compute_supervised_metrics(self.scored_ref)
        cur_sup = self._compute_supervised_metrics(mature_df)
        degraded = (
            len(mature_df) >= MIN_MATURE_LABELS_FOR_DEGRADATION
            and ref_sup["recall"] is not None
            and cur_sup["recall"] is not None
            and (float(ref_sup["recall"]) - float(cur_sup["recall"])) >= RECALL_DEGRADATION_TOLERANCE
        )
        drift = analyze_window_drift(self.scored_ref, self.scored_cur, performance_degraded=degraded)
        return self._record("calculate_feature_drift", {}, drift)

    def analyse_account_behaviour(self) -> dict[str, Any]:
        mature_df = self._mature_cur()
        fraud_cur = mature_df[mature_df["is_fraud"] == 1]
        res = {
            "ref_mean_amount": round(float(self.scored_ref["amount"].mean()), 2) if len(self.scored_ref) else 0.0,
            "cur_mean_amount": round(float(self.scored_cur["amount"].mean()), 2) if len(self.scored_cur) else 0.0,
            "ref_mean_7d_velocity": round(float(self.scored_ref["acct_txn_count_7d"].mean()), 3)
            if len(self.scored_ref)
            else 0.0,
            "cur_mean_7d_velocity": round(float(self.scored_cur["acct_txn_count_7d"].mean()), 3)
            if len(self.scored_cur)
            else 0.0,
            "fraud_mean_amount_ratio_cur": round(
                float(fraud_cur["amount_to_acct_mean_ratio"].mean()), 3
            )
            if len(fraud_cur)
            else 0.0,
        }
        return self._record("analyse_account_behaviour", {}, res)

    def analyse_beneficiary_patterns(self) -> dict[str, Any]:
        mature_df = self._mature_cur()
        fraud_cur = mature_df[mature_df["is_fraud"] == 1]
        fraud_ref = self.scored_ref[self.scored_ref["is_fraud"] == 1]
        res = {
            "ref_fraud_new_bene_rate": round(float(fraud_ref["calc_is_new_beneficiary"].mean()), 4)
            if len(fraud_ref)
            else 0.0,
            "cur_fraud_new_bene_rate": round(float(fraud_cur["calc_is_new_beneficiary"].mean()), 4)
            if len(fraud_cur)
            else 0.0,
            "cur_overall_new_bene_rate": round(
                float(self.scored_cur["calc_is_new_beneficiary"].mean()), 4
            )
            if len(self.scored_cur)
            else 0.0,
        }
        return self._record("analyse_beneficiary_patterns", {}, res)

    def analyse_fraud_subtypes(self) -> dict[str, Any]:
        subtypes: dict[str, Any] = {}
        for df_name, df in (("reference", self.scored_ref), ("current", self._mature_cur())):
            f_df = df[df["is_fraud"] == 1]
            sub_map: dict[str, Any] = {}
            for ft, grp in f_df.groupby("fraud_type", observed=True):
                cnt = int(len(grp))
                det = int((grp["fraud_probability"] >= self.threshold).sum())
                sub_map[str(ft)] = {
                    "count": cnt,
                    "detected": det,
                    "recall": round(float(det / max(cnt, 1)), 4),
                }
            subtypes[df_name] = sub_map
        return self._record("analyse_fraud_subtypes", {}, subtypes)

    def analyse_customer_segments(self) -> dict[str, Any]:
        segs: dict[str, Any] = {}
        mature_df = self._mature_cur()
        for p, grp in mature_df.groupby("persona", observed=True):
            y_t = grp["is_fraud"].to_numpy(dtype=int)
            y_p = (grp["fraud_probability"].to_numpy(dtype=float) >= self.threshold).astype(int)
            tp = int(((y_t == 1) & (y_p == 1)).sum())
            fn = int(((y_t == 1) & (y_p == 0)).sum())
            fp = int(((y_t == 0) & (y_p == 1)).sum())
            tn = int(((y_t == 0) & (y_p == 0)).sum())
            segs[str(p)] = {
                "transactions": int(len(grp)),
                "fraud_count": int(tp + fn),
                "recall": round(float(tp / max(tp + fn, 1)), 4) if (tp + fn) else None,
                "fpr": round(float(fp / max(fp + tn, 1)), 4) if (fp + tn) else None,
            }
        return self._record("analyse_customer_segments", {}, segs)

    def analyse_false_positives(self) -> dict[str, Any]:
        mature_df = self._mature_cur()
        fp_df = mature_df[
            (mature_df["is_fraud"] == 0)
            & (mature_df["fraud_probability"] >= self.threshold)
        ]
        res = {
            "false_positive_count": int(len(fp_df)),
            "top_personas": fp_df["persona"].value_counts().head(4).to_dict(),
            "mean_fp_amount": round(float(fp_df["amount"].mean()), 2) if len(fp_df) else 0.0,
        }
        return self._record("analyse_false_positives", {}, res)

    def analyse_false_negatives(self) -> dict[str, Any]:
        mature_df = self._mature_cur()
        fn_df = mature_df[
            (mature_df["is_fraud"] == 1)
            & (mature_df["fraud_probability"] < self.threshold)
        ]
        res = {
            "false_negative_count": int(len(fn_df)),
            "by_fraud_type": fn_df["fraud_type"].value_counts().to_dict(),
            "by_persona": fn_df["persona"].value_counts().to_dict(),
            "mean_fn_amount": round(float(fn_df["amount"].mean()), 2) if len(fn_df) else 0.0,
            "fn_new_beneficiary_rate": round(float(fn_df["calc_is_new_beneficiary"].mean()), 4)
            if len(fn_df)
            else 0.0,
        }
        return self._record("analyse_false_negatives", {}, res)

    def get_confusion_matrix(self) -> dict[str, int]:
        mature_df = self._mature_cur()
        if mature_df.empty:
            return self._record("get_confusion_matrix", {}, {"tn": 0, "fp": 0, "fn": 0, "tp": 0})
        y_t = mature_df["is_fraud"].to_numpy(dtype=int)
        y_p = (mature_df["fraud_probability"].to_numpy(dtype=float) >= self.threshold).astype(int)
        res = {
            "tn": int(((y_t == 0) & (y_p == 0)).sum()),
            "fp": int(((y_t == 0) & (y_p == 1)).sum()),
            "fn": int(((y_t == 1) & (y_p == 0)).sum()),
            "tp": int(((y_t == 1) & (y_p == 1)).sum()),
        }
        return self._record("get_confusion_matrix", {}, res)

    def compare_model_components(self) -> dict[str, Any]:
        tab = self.scored_cur["tabular_probability"].to_numpy(dtype=float)
        anom = self.scored_cur["anomaly_score"].to_numpy(dtype=float)
        res = {
            "mean_tabular_probability": round(float(tab.mean()), 5) if len(tab) else 0.0,
            "mean_anomaly_score": round(float(anom.mean()), 5) if len(anom) else 0.0,
            "disagreement_gt_0_45_rate": round(float(np.mean(np.abs(tab - anom) > 0.45)), 5)
            if len(tab)
            else 0.0,
            "graphsage_active": False,
        }
        return self._record("compare_model_components", {}, res)

    def get_feature_importance(self) -> list[dict[str, Any]]:
        p3_path = Path("artifacts/phase3/phase3_results.json")
        if p3_path.exists():
            data = json.loads(p3_path.read_text(encoding="utf-8"))
            imp = data.get("ablation_comparison", {}).get("xgboost_with_graph", {}).get(
                "top_feature_importance", []
            )
            return self._record("get_feature_importance", {}, imp[:10])
        return self._record("get_feature_importance", {}, [])

    def check_label_availability(self) -> dict[str, Any]:
        if "label_maturity_status" in self.current_df.columns:
            mature = int((self.current_df["label_maturity_status"] == "mature").sum())
            total = int(len(self.current_df))
            res = {"total": total, "mature": mature, "pending": total - mature, "simulated": True}
        else:
            res = {
                "total": int(len(self.current_df)),
                "mature": int(len(self.current_df)),
                "pending": 0,
                "simulated": True,
            }
        return self._record("check_label_availability", {}, res)

    def retrieve_previous_incidents(self, limit: int = 5) -> list[dict[str, Any]]:
        try:
            with db_mod.SessionLocal() as db:
                rows = (
                    db.query(DiagnosticReport)
                    .order_by(DiagnosticReport.created_at.desc())
                    .limit(limit)
                    .all()
                )
                res = [
                    {
                        "incident_id": r.incident_id,
                        "severity": r.severity,
                        "affected_segments": r.affected_segments,
                        "research_objective": r.research_objective,
                    }
                    for r in rows
                ]
        except Exception:
            res = []
        return self._record("retrieve_previous_incidents", {"limit": limit}, res)