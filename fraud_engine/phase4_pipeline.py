"""End-to-end Phase 4 runner: Evidence-Based Model Selection, Calibration, Risk Engine & Registry."""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss

from backend.database import SessionLocal, init_db
from backend.models import AuditLog, ModelVersion
from data_engineering.behavioural_features import get_phase2_feature_columns
from data_engineering.preprocessing import ExecutionProfile
from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    compute_strict_recall_at_fpr,
    select_threshold_for_target_fpr,
)
from fraud_engine.calibration.calibrator import (
    ProbabilityCalibrator,
    compute_ece,
    fit_and_evaluate_calibrator,
)
from fraud_engine.ensemble.scorer import select_best_ensemble_on_validation
from fraud_engine.graph.features import GRAPH_NUMERIC_FEATURES
from fraud_engine.inference.decision_engine import (
    BankingRiskDecisionEngine,
    CostModelConfig,
    compute_operational_cost,
    optimize_risk_thresholds,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _sort_chronologically(df: pd.DataFrame) -> pd.DataFrame:
    if {"timestamp", "transaction_id"}.issubset(df.columns):
        return df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
            drop=True
        )
    return df.reset_index(drop=True)


def _compute_per_fraud_type_metrics(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Compute detection counts, recall, and detected/missed EUR value per fraud typology."""
    if "fraud_type" not in df.columns or "is_fraud" not in df.columns:
        return {}
    work = df.loc[df["is_fraud"] == 1, ["fraud_type", "amount"]].copy()
    if work.empty:
        return {}
    work["prob"] = np.asarray(y_prob, dtype=float)[df["is_fraud"].to_numpy(dtype=int) == 1]
    work["detected"] = (work["prob"] >= threshold).astype(int)

    out: dict[str, dict[str, Any]] = {}
    for ft, grp in work.groupby("fraud_type", observed=True):
        cnt = int(len(grp))
        det = int(grp["detected"].sum())
        det_eur = float(grp.loc[grp["detected"] == 1, "amount"].sum())
        miss_eur = float(grp.loc[grp["detected"] == 0, "amount"].sum())
        out[str(ft)] = {
            "count": cnt,
            "detected": det,
            "missed": cnt - det,
            "recall": round(float(det / max(cnt, 1)), 6),
            "detected_eur": round(det_eur, 2),
            "missed_eur": round(miss_eur, 2),
        }
    return out


def _select_best_base_model(
    val_df: pd.DataFrame,
    p2_dir: Path,
    p3_dir: Path,
    num_beh: list[str],
    cat_cols: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare Phase 2 (Behavioural+IForest) vs Phase 3 (+Chronological Graph) on validation."""
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    candidates_spec: list[dict[str, Any]] = []

    p2_path = p2_dir / "xgboost_phase2_behavioural_anomaly.joblib"
    if p2_path.exists():
        b2 = joblib.load(p2_path)
        cols2 = list(b2.get("feature_columns") or (num_beh + ["anomaly_score"] + cat_cols))
        candidates_spec.append(
            {
                "name": "phase2_behavioural_anomaly",
                "feature_pipeline_version": "v2.0_behavioural_anomaly",
                "artifact_path": str(p2_path),
                "model": b2.get("model", b2.get("xgb_model")),
                "preprocessor": b2["preprocessor"],
                "feature_columns": cols2,
                "uses_graph_features": False,
            }
        )

    p3_path = p3_dir / "xgboost_phase3_with_graph.joblib"
    if p3_path.exists():
        b3 = joblib.load(p3_path)
        cols3 = list(
            b3.get("feature_columns")
            or (num_beh + ["anomaly_score"] + list(GRAPH_NUMERIC_FEATURES) + cat_cols)
        )
        candidates_spec.append(
            {
                "name": "phase3_behavioural_anomaly_graph",
                "feature_pipeline_version": "v3.0_behavioural_graph",
                "artifact_path": str(p3_path),
                "model": b3.get("model", b3.get("xgb_model")),
                "preprocessor": b3["preprocessor"],
                "feature_columns": cols3,
                "uses_graph_features": True,
            }
        )

    if not candidates_spec:
        raise FileNotFoundError(f"No Phase 2 or Phase 3 XGBoost artifacts found in {p2_dir} / {p3_dir}")

    comparison: dict[str, dict[str, Any]] = {}
    winner = candidates_spec[0]
    best_rank = (-1.0, -1.0, -1.0)

    for cand in candidates_spec:
        X_v = cand["preprocessor"].transform(val_df[cand["feature_columns"]])
        probs_v = cand["model"].predict_proba(X_v)[:, 1]
        ap = float(average_precision_score(y_val, probs_v)) if len(np.unique(y_val)) == 2 else 0.0
        strict_1pct = compute_strict_recall_at_fpr(y_val, probs_v, target_fpr=0.01)
        brier = float(brier_score_loss(y_val, np.clip(probs_v, 0.0, 1.0)))

        comparison[cand["name"]] = {
            "artifact_path": cand["artifact_path"],
            "feature_count": len(cand["feature_columns"]),
            "uses_graph_features": cand["uses_graph_features"],
            "average_precision": round(ap, 6),
            "strict_recall_at_1pct_fpr": strict_1pct["recall_at_target_fpr"],
            "strict_actual_fpr": strict_1pct["actual_fpr"],
            "raw_brier_score": round(brier, 6),
        }
        rank = (round(ap, 6), round(strict_1pct["recall_at_target_fpr"], 6), -round(brier, 6))
        if rank > best_rank:
            best_rank = rank
            winner = cand

    rationale = (
        "Selected Phase 2 (behavioural + anomaly features) because it achieved higher validation "
        "PR-AUC than Phase 3 (+graph features); NetworkX chronological graph features are retained "
        "for relationship investigation and visualization rather than forced into the classifier."
        if not winner["uses_graph_features"]
        else "Selected Phase 3 (behavioural + anomaly + chronological graph features) based on validation PR-AUC."
    )
    summary = {
        "selected_base_model": winner["name"],
        "selection_policy": "highest_validation_average_precision_then_strict_recall_at_1pct_fpr",
        "rationale": rationale,
        "candidates": comparison,
    }
    logger.info("Base model selection chose '%s': %s", winner["name"], comparison[winner["name"]])
    return winner, summary


def run_phase4(
    profile: ExecutionProfile = "lightweight",
    phase23_cfg_path: str | Path = "configs/phase2_3.yaml",
    phase45_cfg_path: str | Path = "configs/phase4_5.yaml",
) -> dict[str, Any]:
    """Build calibrated Phase 4 model, risk thresholds, persisted bundle, and DB registration."""
    c23 = yaml.safe_load(Path(phase23_cfg_path).read_text(encoding="utf-8"))
    c45 = yaml.safe_load(Path(phase45_cfg_path).read_text(encoding="utf-8"))

    graph_dir = Path(c45["paths"]["features_dir"]) / f"graph_{profile}"
    p2_dir = Path(c45["paths"]["phase2_artifacts_dir"])
    p3_dir = Path(c45["paths"]["phase3_artifacts_dir"])
    p4_dir = Path(c45["paths"]["phase4_artifacts_dir"])
    p4_dir.mkdir(parents=True, exist_ok=True)

    train_path = graph_dir / "train.parquet"
    train_df = pd.read_parquet(train_path) if train_path.exists() else None
    val_df = _sort_chronologically(pd.read_parquet(graph_dir / "validation.parquet"))
    mon_df = _sort_chronologically(pd.read_parquet(graph_dir / "monitoring.parquet"))

    if_bundle = joblib.load(p2_dir / "isolation_forest.joblib")

    num_beh, cat_cols = get_phase2_feature_columns(
        include_historical_crossborder_ratio=c23["behavioural_features"][
            "include_historical_crossborder_ratio"
        ]
    )

    # 0. Evidence-based selection between Phase 2 (no graph) and Phase 3 (+graph)
    winner, base_selection = _select_best_base_model(
        val_df=val_df,
        p2_dir=p2_dir,
        p3_dir=p3_dir,
        num_beh=num_beh,
        cat_cols=cat_cols,
    )
    xgb_model = winner["model"]
    preprocessor = winner["preprocessor"]
    feature_columns = winner["feature_columns"]
    feature_pipeline_version = winner["feature_pipeline_version"]

    X_val = preprocessor.transform(val_df[feature_columns])
    xgb_val = xgb_model.predict_proba(X_val)[:, 1]
    anom_val = val_df["anomaly_score"].to_numpy(dtype=float)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    amt_val = val_df["amount"].to_numpy(dtype=float)

    X_mon = preprocessor.transform(mon_df[feature_columns])
    xgb_mon = xgb_model.predict_proba(X_mon)[:, 1]
    anom_mon = mon_df["anomaly_score"].to_numpy(dtype=float)
    y_mon = mon_df["is_fraud"].to_numpy(dtype=int)
    amt_mon = mon_df["amount"].to_numpy(dtype=float)

    hist_prevalence = (
        float(train_df["is_fraud"].mean())
        if (train_df is not None and len(train_df) > 0)
        else float(np.mean(y_val))
    )

    # 1. Select best scoring strategy on chronological validation
    ens_cfg = c45["ensemble"]
    ensemble_scorer, ens_summary = select_best_ensemble_on_validation(
        y_val=y_val,
        xgb_val=xgb_val,
        anomaly_val=anom_val,
        initial_weights=ens_cfg["initial_weights"],
        min_xgb_weight=ens_cfg["min_xgb_weight"],
    )

    raw_val = ensemble_scorer.score(xgb_val, anom_val)
    raw_mon = ensemble_scorer.score(xgb_mon, anom_mon)

    # 2. Fit & evaluate probability calibrator via chronological forward-chaining OOF
    cal_cfg = c45["calibration"]
    calibrator, cal_report = fit_and_evaluate_calibrator(
        y_val=y_val,
        raw_val_probs=raw_val,
        method=cal_cfg["method"],
        n_bins=cal_cfg["n_bins"],
    )
    cal_val = calibrator.transform(raw_val)
    cal_mon = calibrator.transform(raw_mon)

    # Strictly disjoint chronological holdout check inside validation (first 50% fits, second 50% evaluates)
    chron_holdout_check: dict[str, Any] = {}
    mid = len(y_val) // 2
    if mid >= 10 and int((y_val[:mid] == 1).sum()) >= 2 and int((y_val[mid:] == 1).sum()) >= 2:
        half_cal = ProbabilityCalibrator(method=cal_cfg["method"]).fit(y_val[:mid], raw_val[:mid])
        half_eval_p = half_cal.transform(raw_val[mid:])
        half_thresh_1pct = select_threshold_for_target_fpr(
            y_val[:mid], half_cal.transform(raw_val[:mid]), target_fpr=0.01
        )
        half_metrics = compute_classification_and_banking_metrics(
            y_true=y_val[mid:],
            y_prob=half_eval_p,
            threshold=half_thresh_1pct,
            amounts=amt_val[mid:],
        )
        chron_holdout_check = {
            "fit_samples": int(mid),
            "eval_samples": int(len(y_val) - mid),
            "threshold_selected_on_first_half_at_1pct_fpr": round(float(half_thresh_1pct), 6),
            "brier_after_out_of_sample": round(float(brier_score_loss(y_val[mid:], half_eval_p)), 6),
            "ece_after_out_of_sample": round(
                float(compute_ece(y_val[mid:], half_eval_p, n_bins=cal_cfg["n_bins"])), 6
            ),
            "out_of_sample_metrics": half_metrics,
        }

    # 3. Cost-sensitive banking threshold selection (frozen on validation)
    rd_cfg = c45["risk_decision"]
    cost_cfg = CostModelConfig(
        missed_fraud_cost_multiplier=rd_cfg["missed_fraud_cost_multiplier"],
        investigation_cost_eur=rd_cfg["investigation_cost_eur"],
        genuine_disruption_cost_eur=rd_cfg["genuine_disruption_cost_eur"],
        max_review_capacity_per_10k=rd_cfg["max_review_capacity_per_10k"],
        target_fpr=rd_cfg["target_fpr"],
    )
    thresholds, val_cost_report = optimize_risk_thresholds(
        y_val=y_val,
        cal_probs_val=cal_val,
        amounts_val=amt_val,
        cost_cfg=cost_cfg,
        low_risk_factor=rd_cfg["low_risk_factor"],
        high_risk_factor=rd_cfg["high_risk_factor"],
    )
    decision_engine = BankingRiskDecisionEngine(thresholds=thresholds, cost_cfg=cost_cfg)

    val_metrics = compute_classification_and_banking_metrics(
        y_true=y_val,
        y_prob=cal_val,
        threshold=thresholds.operating_alert_threshold,
        amounts=amt_val,
    )
    mon_metrics = compute_classification_and_banking_metrics(
        y_true=y_mon,
        y_prob=cal_mon,
        threshold=thresholds.operating_alert_threshold,
        amounts=amt_mon,
    )
    mon_cost_report = compute_operational_cost(
        y_true=y_mon,
        y_prob=cal_mon,
        amounts=amt_mon,
        threshold=thresholds.operating_alert_threshold,
        cost_cfg=cost_cfg,
    )

    # Strict FPR <= 1.0% threshold selected on validation and frozen for monitoring/test
    val_thresh_1pct = select_threshold_for_target_fpr(y_val, cal_val, target_fpr=0.01)
    val_metrics_1pct = compute_classification_and_banking_metrics(
        y_true=y_val,
        y_prob=cal_val,
        threshold=val_thresh_1pct,
        amounts=amt_val,
    )
    mon_metrics_1pct = compute_classification_and_banking_metrics(
        y_true=y_mon,
        y_prob=cal_mon,
        threshold=val_thresh_1pct,
        amounts=amt_mon,
    )

    val_per_type = _compute_per_fraud_type_metrics(
        val_df, cal_val, thresholds.operating_alert_threshold
    )
    mon_per_type = _compute_per_fraud_type_metrics(
        mon_df, cal_mon, thresholds.operating_alert_threshold
    )

    selected_strategy = str(ens_summary.get("selected_strategy", "xgb_only"))
    is_single_xgb = selected_strategy == "xgb_only"
    model_type_label = (
        f"calibrated_xgb_{winner['name']}"
        if is_single_xgb
        else f"calibrated_ensemble_{winner['name']}"
    )
    model_version = "v1.0_phase4"
    bundle_path = p4_dir / "phase4_active_bundle.joblib"
    joblib.dump(
        {
            "xgb_model": xgb_model,
            "preprocessor": preprocessor,
            "feature_columns": feature_columns,
            "iforest_bundle": if_bundle,
            "ensemble_scorer": ensemble_scorer,
            "calibrator": calibrator,
            "decision_engine": decision_engine,
            "model_version": model_version,
            "model_type": model_type_label,
            "selected_base_model": winner["name"],
            "selected_strategy": selected_strategy,
            "feature_pipeline_version": feature_pipeline_version,
            "validation_1pct_fpr_threshold": round(float(val_thresh_1pct), 6),
            "historical_train_prevalence": round(hist_prevalence, 6),
        },
        bundle_path,
    )

    # 4. Initialize SQLite schema & register active model in model_versions
    init_db()
    thresh_payload = {
        "low_risk_max": thresholds.low_risk_max,
        "additional_verification_max": thresholds.additional_verification_max,
        "manual_review_max": thresholds.manual_review_max,
        "operating_alert_threshold": thresholds.operating_alert_threshold,
        "validation_1pct_fpr_threshold": round(float(val_thresh_1pct), 6),
    }
    with SessionLocal() as db:
        db.query(ModelVersion).update({ModelVersion.is_active: False})
        existing = (
            db.query(ModelVersion).filter(ModelVersion.model_version == model_version).first()
        )
        if existing is None:
            mv = ModelVersion(
                model_id=f"MDL_{uuid.uuid4().hex[:10]}",
                model_version=model_version,
                model_type=model_type_label,
                status="active",
                training_dataset=f"SynSEPA_{profile}",
                feature_pipeline_version=feature_pipeline_version,
                hyperparameters=c23["xgboost"],
                validation_metrics=val_metrics,
                calibration_config=cal_report,
                threshold_config=thresh_payload,
                artifact_path=str(bundle_path),
                is_active=True,
            )
            db.add(mv)
        else:
            existing.model_type = model_type_label
            existing.status = "active"
            existing.is_active = True
            existing.feature_pipeline_version = feature_pipeline_version
            existing.validation_metrics = val_metrics
            existing.calibration_config = cal_report
            existing.threshold_config = thresh_payload
            existing.artifact_path = str(bundle_path)
            mv = existing

        db.add(
            AuditLog(
                log_id=f"LOG_{uuid.uuid4().hex[:10]}",
                actor="phase4_pipeline",
                action="activate_initial_model",
                entity_type="model_version",
                entity_id=mv.model_id,
                details={
                    "model_version": model_version,
                    "selected_base_model": winner["name"],
                    "selected_strategy": selected_strategy,
                    "bundle_path": str(bundle_path),
                },
            )
        )
        db.commit()

    results = {
        "profile": profile,
        "model_version": model_version,
        "model_type": model_type_label,
        "feature_pipeline_version": feature_pipeline_version,
        "historical_train_prevalence": round(hist_prevalence, 6),
        "bundle_path": str(bundle_path),
        "base_model_selection": base_selection,
        "ensemble_selection": ens_summary,
        "calibration_report": cal_report,
        "chronological_holdout_validation_check": chron_holdout_check,
        "risk_thresholds": thresh_payload,
        "cost_formula_documentation": {
            "formula": (
                "Total Cost (EUR) = missed_fraud_cost_multiplier * sum(amount_FN) "
                "+ investigation_cost_eur * (TP + FP) "
                "+ genuine_disruption_cost_eur * FP"
            ),
            "note": "Assumed research cost parameters (not proprietary bank figures).",
            "missed_fraud_cost_multiplier": rd_cfg["missed_fraud_cost_multiplier"],
            "investigation_cost_eur": rd_cfg["investigation_cost_eur"],
            "genuine_disruption_cost_eur": rd_cfg["genuine_disruption_cost_eur"],
            "target_fpr_policy": rd_cfg["target_fpr"],
            "max_review_capacity_per_10k": rd_cfg["max_review_capacity_per_10k"],
        },
        "validation_metrics": val_metrics,
        "validation_metrics_at_1pct_fpr": val_metrics_1pct,
        "validation_per_fraud_type": val_per_type,
        "validation_cost_report": val_cost_report,
        "monitoring_metrics": mon_metrics,
        "monitoring_metrics_at_1pct_fpr": mon_metrics_1pct,
        "monitoring_per_fraud_type": mon_per_type,
        "monitoring_cost_report": mon_cost_report,
    }
    out_json = p4_dir / "phase4_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Phase 4 complete (%s). Active bundle & results saved to %s", model_type_label, p4_dir)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4: Ensemble, Calibration & API Bundle")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    args = parser.parse_args()
    run_phase4(profile=args.profile)


if __name__ == "__main__":
    main()