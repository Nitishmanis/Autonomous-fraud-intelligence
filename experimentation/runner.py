"""Isolated deterministic ML experiment runner operating only on development data."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from backend import database as db_mod
from backend.models import Experiment, ExperimentMetric, ModelVersion
from data_engineering.behavioural_features import get_phase2_feature_columns
from data_engineering.features import build_preprocessor
from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    evaluate_by_segments,
)
from experimentation.configurations import HypothesisSpec
from experimentation.optimisation import run_bounded_optuna_xgb
from fraud_engine.calibration.calibrator import fit_and_evaluate_calibrator
from fraud_engine.ensemble.scorer import EnsembleConfig, EnsembleScorer
from fraud_engine.graph.features import GRAPH_NUMERIC_FEATURES
from fraud_engine.inference.decision_engine import (
    BankingRiskDecisionEngine,
    CostModelConfig,
    compute_operational_cost,
    optimize_risk_thresholds,
)
from guardrails.validators import validate_experiment_config

logger = logging.getLogger(__name__)


def _filter_mature_only(df: pd.DataFrame, split_label: str) -> pd.DataFrame:
    """Exclude pending/unconfirmed labels so immature transfers never enter training or evaluation."""
    if "label_maturity_status" in df.columns:
        mature = df[df["label_maturity_status"] == "mature"].copy()
        excluded = len(df) - len(mature)
        if excluded > 0:
            logger.info(
                "Excluded %d pending/immature label rows from %s (retained %d mature rows)",
                excluded,
                split_label,
                len(mature),
            )
        return mature
    return df


def _split_validation_chronologically(
    val_df: pd.DataFrame,
    es_fraction: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split validation chronologically into early-stopping/tuning vs calibration/threshold slices."""
    ordered = (
        val_df.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)
        if {"timestamp", "transaction_id"}.issubset(val_df.columns)
        else val_df.reset_index(drop=True)
    )
    if len(ordered) < 50:
        return ordered, ordered
    cut = int(len(ordered) * es_fraction)
    val_es = ordered.iloc[:cut].copy()
    val_cal = ordered.iloc[cut:].copy()
    if int((val_es["is_fraud"] == 1).sum()) >= 2 and int((val_cal["is_fraud"] == 1).sum()) >= 2:
        return val_es, val_cal
    return ordered, ordered


def load_development_partitions(
    profile: str = "lightweight",
    features_dir: str | Path = "data/features",
    simulations_dir: str | Path = "data/simulations",
) -> dict[str, pd.DataFrame]:
    """Load strictly development & adaptation partitions (NEVER holdout_test)."""
    graph_dir = Path(features_dir) / f"graph_{profile}"
    train_df = pd.read_parquet(graph_dir / "train.parquet")
    val_df = pd.read_parquet(graph_dir / "validation.parquet")
    mon_df = pd.read_parquet(graph_dir / "monitoring.parquet")

    sim5_path = Path(simulations_dir) / "scenario5_emerging_fraud_shift.parquet"
    if sim5_path.exists():
        adapt_full = pd.read_parquet(sim5_path)
    else:
        adapt_full = mon_df

    adapt_full = adapt_full.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    mid = len(adapt_full) // 2
    adapt_train = _filter_mature_only(adapt_full.iloc[:mid].copy(), "adaptation_train")
    adapt_val = _filter_mature_only(adapt_full.iloc[mid:].copy(), "adaptation_val")

    return {
        "train": train_df,
        "validation": val_df,
        "adaptation_train": adapt_train,
        "adaptation_val": adapt_val,
    }


def _default_feature_columns(
    drop_features: list[str] | None = None,
    include_graph_features: bool = False,
    available_columns: set[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Select candidate numeric & categorical columns matching the active champion feature set."""
    num_beh, cat_cols = get_phase2_feature_columns(include_historical_crossborder_ratio=True)
    num_cols = list(num_beh) + ["anomaly_score"]
    if include_graph_features:
        num_cols = num_cols + list(GRAPH_NUMERIC_FEATURES)

    drops = set(drop_features or [])
    num_cols = [c for c in num_cols if c not in drops]
    cat_cols = [c for c in cat_cols if c not in drops]
    if available_columns is not None:
        num_cols = [c for c in num_cols if c in available_columns]
        cat_cols = [c for c in cat_cols if c in available_columns]
    return num_cols, cat_cols


def run_controlled_experiment(
    incident_id: str,
    hypothesis: HypothesisSpec,
    iteration: int,
    profile: str = "lightweight",
    phase4_dir: str | Path = "artifacts/phase4",
    experiments_dir: str | Path = "artifacts/experiments",
    acceptance_cfg: dict[str, Any] | None = None,
    partitions: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Execute one validated ML experiment on development data and record metrics."""
    exp_id = f"EXP_{uuid.uuid4().hex[:10]}"
    cfg = hypothesis.experimental_config
    cfg_dict = cfg.model_dump()

    ok_cfg, cfg_violations = validate_experiment_config(cfg_dict)
    if not ok_cfg:
        return {
            "experiment_id": exp_id,
            "incident_id": incident_id,
            "hypothesis_id": hypothesis.hypothesis_id,
            "iteration": iteration,
            "status": "rejected_by_guardrail",
            "constraint_violations": cfg_violations,
            "recommendation": "Reject configuration due to guardrail violation.",
        }

    t0 = time.perf_counter()
    parts = partitions or load_development_partitions(profile=profile)
    active_bundle = joblib.load(Path(phase4_dir) / "phase4_active_bundle.joblib")

    train_base = _filter_mature_only(parts["train"], "train")
    val_df = _filter_mature_only(parts["validation"], "validation")
    adapt_train = _filter_mature_only(parts["adaptation_train"], "adaptation_train")
    adapt_val = _filter_mature_only(parts["adaptation_val"], "adaptation_val")

    val_es, val_cal = _split_validation_chronologically(val_df, es_fraction=0.60)
    accounting_cost_cfg = CostModelConfig()

    # Evaluate active champion baseline on adaptation_val
    base_feature_cols = list(active_bundle["feature_columns"])
    X_eval_base = active_bundle["preprocessor"].transform(adapt_val[base_feature_cols])
    base_xgb_p = active_bundle["xgb_model"].predict_proba(X_eval_base)[:, 1]
    base_anom = adapt_val["anomaly_score"].to_numpy(dtype=float)
    base_raw = active_bundle["ensemble_scorer"].score(base_xgb_p, base_anom)
    base_cal = active_bundle["calibrator"].transform(base_raw)
    base_thresh = float(active_bundle["decision_engine"].thresholds.operating_alert_threshold)
    y_eval = adapt_val["is_fraud"].to_numpy(dtype=int)
    amt_eval = adapt_val["amount"].to_numpy(dtype=float)

    baseline_metrics = compute_classification_and_banking_metrics(
        y_true=y_eval,
        y_prob=base_cal,
        threshold=base_thresh,
        amounts=amt_eval,
    )
    baseline_cost = compute_operational_cost(
        y_eval, base_cal, amt_eval, base_thresh, accounting_cost_cfg
    )
    baseline_metrics["operational_cost_eur"] = baseline_cost["total_estimated_operational_cost_eur"]
    baseline_metrics["cost_breakdown"] = baseline_cost

    # Build candidate training set based on approved train_source (strictly mature labels only)
    op = cfg.operation
    if cfg.train_source == "train_only" or adapt_train.empty:
        tr_df = train_base
    else:
        tr_df = pd.concat([train_base, adapt_train], ignore_index=True)

    champion_uses_graph = any(c in base_feature_cols for c in GRAPH_NUMERIC_FEATURES)
    num_cols, cat_cols = _default_feature_columns(
        drop_features=cfg.drop_features,
        include_graph_features=champion_uses_graph,
        available_columns=set(tr_df.columns) & set(val_df.columns) & set(adapt_val.columns),
    )
    feat_cols = num_cols + cat_cols
    preprocessor = build_preprocessor(num_cols, cat_cols)

    xgb_model = active_bundle["xgb_model"]
    ensemble_scorer = active_bundle["ensemble_scorer"]
    calibrator = active_bundle["calibrator"]
    used_hyperparams = dict(cfg.hyperparameters)

    if op in {
        "retrain_recent_mature",
        "tune_xgboost",
        "adjust_class_weight",
        "remove_unstable_features",
        "optuna_tune_xgboost",
    }:
        X_tr = preprocessor.fit_transform(tr_df[feat_cols])
        y_tr = tr_df["is_fraud"].to_numpy(dtype=int)
        X_val_es = preprocessor.transform(val_es[feat_cols])
        y_val_es = val_es["is_fraud"].to_numpy(dtype=int)

        if op == "optuna_tune_xgboost":
            opt_res = run_bounded_optuna_xgb(
                X_tr, y_tr, X_val_es, y_val_es, n_trials=6, timeout_sec=35, random_seed=cfg.random_seed
            )
            used_hyperparams.update(opt_res["best_params"])

        pos_n = int((y_tr == 1).sum())
        neg_n = int((y_tr == 0).sum())
        spw_mult = float(used_hyperparams.get("scale_pos_weight_multiplier", 1.0))
        spw = float(neg_n / max(pos_n, 1)) * spw_mult

        xgb_params = {
            "n_estimators": int(used_hyperparams.get("n_estimators", 300)),
            "max_depth": int(used_hyperparams.get("max_depth", 5)),
            "learning_rate": float(used_hyperparams.get("learning_rate", 0.05)),
            "min_child_weight": int(used_hyperparams.get("min_child_weight", 5)),
            "subsample": float(used_hyperparams.get("subsample", 0.8)),
            "colsample_bytree": float(used_hyperparams.get("colsample_bytree", 0.8)),
            "reg_alpha": float(used_hyperparams.get("reg_alpha", 0.2)),
            "reg_lambda": float(used_hyperparams.get("reg_lambda", 1.5)),
            "scale_pos_weight": spw,
            "eval_metric": "aucpr",
            "tree_method": "hist",
            "random_state": cfg.random_seed,
            "n_jobs": -1,
            "early_stopping_rounds": 25,
        }
        xgb_model = XGBClassifier(**xgb_params)
        xgb_model.fit(X_tr, y_tr, eval_set=[(X_val_es, y_val_es)], verbose=False)

        # Fit isotonic calibrator on the strictly disjoint chronological val_cal slice
        X_val_cal = preprocessor.transform(val_cal[feat_cols])
        y_val_cal = val_cal["is_fraud"].to_numpy(dtype=int)
        raw_val_cal_p = xgb_model.predict_proba(X_val_cal)[:, 1]
        calibrator, _ = fit_and_evaluate_calibrator(y_val_cal, raw_val_cal_p, method="isotonic")
        ensemble_scorer = EnsembleScorer(EnsembleConfig(strategy="xgb_only"))
    else:
        preprocessor = active_bundle["preprocessor"]
        feat_cols = base_feature_cols
        if op == "modify_ensemble_weights" and cfg.ensemble_weights:
            ensemble_scorer = EnsembleScorer(
                EnsembleConfig(strategy="weighted", weights=cfg.ensemble_weights)
            )
        if op == "calibrate_probabilities":
            X_v = preprocessor.transform(val_cal[feat_cols])
            raw_v = ensemble_scorer.score(
                xgb_model.predict_proba(X_v)[:, 1], val_cal["anomaly_score"].to_numpy(dtype=float)
            )
            calibrator, _ = fit_and_evaluate_calibrator(
                val_cal["is_fraud"].to_numpy(dtype=int),
                raw_v,
                method=cfg.calibration_method or "isotonic",
            )

    # Score adaptation_val with candidate
    X_cand_eval = preprocessor.transform(adapt_val[feat_cols])
    cand_xgb_p = xgb_model.predict_proba(X_cand_eval)[:, 1]
    cand_anom = adapt_val["anomaly_score"].to_numpy(dtype=float)
    cand_raw = ensemble_scorer.score(cand_xgb_p, cand_anom)
    cand_cal = calibrator.transform(cand_raw)

    # Select threshold strictly outside adapt_val
    if op == "adjust_threshold" and not adapt_train.empty:
        X_at = preprocessor.transform(adapt_train[feat_cols])
        at_cal = calibrator.transform(
            ensemble_scorer.score(
                xgb_model.predict_proba(X_at)[:, 1],
                adapt_train["anomaly_score"].to_numpy(dtype=float),
            )
        )
        thresholds, _ = optimize_risk_thresholds(
            adapt_train["is_fraud"].to_numpy(dtype=int),
            at_cal,
            adapt_train["amount"].to_numpy(dtype=float),
            CostModelConfig(target_fpr=cfg.target_fpr),
        )
    else:
        X_cal_ref = preprocessor.transform(val_cal[feat_cols])
        ref_raw = ensemble_scorer.score(
            xgb_model.predict_proba(X_cal_ref)[:, 1], val_cal["anomaly_score"].to_numpy(dtype=float)
        )
        ref_cal = calibrator.transform(ref_raw)
        thresholds, _ = optimize_risk_thresholds(
            val_cal["is_fraud"].to_numpy(dtype=int),
            ref_cal,
            val_cal["amount"].to_numpy(dtype=float),
            CostModelConfig(target_fpr=cfg.target_fpr),
        )

    cand_thresh = float(thresholds.operating_alert_threshold)
    candidate_metrics = compute_classification_and_banking_metrics(
        y_true=y_eval,
        y_prob=cand_cal,
        threshold=cand_thresh,
        amounts=amt_eval,
    )
    cand_cost = compute_operational_cost(
        y_eval, cand_cal, amt_eval, cand_thresh, accounting_cost_cfg
    )
    candidate_metrics["operational_cost_eur"] = cand_cost["total_estimated_operational_cost_eur"]
    candidate_metrics["cost_breakdown"] = cand_cost
    candidate_segments = evaluate_by_segments(adapt_val, cand_cal, cand_thresh)

    acc = acceptance_cfg or {}
    max_fpr = float(acc.get("max_permitted_fpr", 0.02))
    max_workload = float(acc.get("max_review_workload_per_10k", 180.0))
    violations: list[str] = []
    if candidate_metrics["false_positive_rate"] > max_fpr:
        violations.append(
            f"FPR {candidate_metrics['false_positive_rate']:.4f} > max {max_fpr:.4f}"
        )
    workload_10k = candidate_metrics["banking_operational"]["alerts_per_10k_txns"]
    if workload_10k > max_workload:
        violations.append(f"Workload {workload_10k:.1f}/10k > max {max_workload:.1f}/10k")

    metric_diffs = {
        "recall_delta": round(candidate_metrics["recall"] - baseline_metrics["recall"], 6),
        "precision_delta": round(candidate_metrics["precision"] - baseline_metrics["precision"], 6),
        "fpr_delta": round(
            candidate_metrics["false_positive_rate"] - baseline_metrics["false_positive_rate"], 6
        ),
        "pr_auc_delta": round(
            (candidate_metrics["average_precision"] or 0.0)
            - (baseline_metrics["average_precision"] or 0.0),
            6,
        ),
        "operational_cost_delta_eur": round(
            candidate_metrics["operational_cost_eur"] - baseline_metrics["operational_cost_eur"], 2
        ),
    }

    runtime_sec = round(time.perf_counter() - t0, 3)

    exp_out_dir = Path(experiments_dir) / incident_id
    exp_out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = exp_out_dir / f"{exp_id}_bundle.joblib"
    cand_version = f"v_cand_{exp_id.lower()}"
    joblib.dump(
        {
            "xgb_model": xgb_model,
            "preprocessor": preprocessor,
            "feature_columns": feat_cols,
            "iforest_bundle": active_bundle["iforest_bundle"],
            "ensemble_scorer": ensemble_scorer,
            "calibrator": calibrator,
            "decision_engine": BankingRiskDecisionEngine(thresholds=thresholds),
            "model_version": cand_version,
            "feature_pipeline_version": active_bundle["feature_pipeline_version"],
        },
        artifact_path,
    )

    feasible = len(violations) == 0
    improved = metric_diffs["recall_delta"] > 0.0 or (
        metric_diffs["recall_delta"] >= -0.005 and metric_diffs["pr_auc_delta"] > 0.005
    )
    status = (
        "completed_feasible_improved"
        if (feasible and improved)
        else ("completed_feasible_no_gain" if feasible else "completed_constraint_violated")
    )

    db_mod.init_db()
    cand_model_id = f"MDL_{uuid.uuid4().hex[:10]}"
    with db_mod.SessionLocal() as db:
        db.add(
            ModelVersion(
                model_id=cand_model_id,
                model_version=cand_version,
                model_type=f"candidate_{op}",
                status="candidate" if (feasible and improved) else "experimental",
                training_dataset=f"SynSEPA_{profile}_{cfg.train_source}",
                feature_pipeline_version=active_bundle["feature_pipeline_version"],
                hyperparameters=used_hyperparams,
                validation_metrics=candidate_metrics,
                threshold_config={"operating_alert_threshold": cand_thresh},
                artifact_path=str(artifact_path),
                is_active=False,
            )
        )
        db.add(
            Experiment(
                experiment_id=exp_id,
                incident_id=incident_id,
                hypothesis_id=hypothesis.hypothesis_id,
                iteration=iteration,
                dataset_version=f"SynSEPA_{profile}",
                feature_version=active_bundle["feature_pipeline_version"],
                model_config=cfg_dict,
                hyperparameters=used_hyperparams,
                status=status,
                training_runtime_sec=runtime_sec,
                artifact_path=str(artifact_path),
                candidate_model_id=cand_model_id,
            )
        )
        db.add(
            ExperimentMetric(
                experiment_id=exp_id,
                split_name="adaptation_val",
                precision=candidate_metrics["precision"],
                recall=candidate_metrics["recall"],
                f1_score=candidate_metrics["f1_score"],
                false_positive_rate=candidate_metrics["false_positive_rate"],
                average_precision=candidate_metrics["average_precision"],
                roc_auc=candidate_metrics["roc_auc"],
                operational_cost_eur=candidate_metrics["operational_cost_eur"],
                constraint_violations=violations,
            )
        )
        db.commit()

    return {
        "experiment_id": exp_id,
        "candidate_model_id": cand_model_id,
        "candidate_model_version": cand_version,
        "incident_id": incident_id,
        "hypothesis_id": hypothesis.hypothesis_id,
        "iteration": iteration,
        "operation": op,
        "dataset_version": f"SynSEPA_{profile}",
        "feature_version": active_bundle["feature_pipeline_version"],
        "hyperparameters": used_hyperparams,
        "baseline_threshold": base_thresh,
        "candidate_threshold": cand_thresh,
        "baseline_metrics": baseline_metrics,
        "candidate_metrics": candidate_metrics,
        "candidate_segments": candidate_segments,
        "metric_differences": metric_diffs,
        "constraint_violations": violations,
        "feasible": feasible,
        "training_runtime_sec": runtime_sec,
        "artifact_path": str(artifact_path),
        "status": status,
        "recommendation": (
            "Promote to candidate pool" if (feasible and improved) else "Retain champion or refine hypothesis"
        ),
    }