"""Deterministic independent validation on reserved chronological holdout data."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend import database as db_mod
from backend.models import AuditLog, ModelVersion
from data_engineering.validation import (
    ACCOUNT_GENERATION_RULE_COLUMNS,
    FORBIDDEN_DIRECT_MODEL_COLUMNS,
)
from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    evaluate_by_segments,
)
from fraud_engine.calibration.calibrator import compute_ece


def _score_bundle_on_df(bundle: dict[str, Any], df: pd.DataFrame) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    feat_cols = bundle["feature_columns"]
    X = bundle["preprocessor"].transform(df[feat_cols])
    xgb_p = bundle["xgb_model"].predict_proba(X)[:, 1]
    anom = df["anomaly_score"].to_numpy(dtype=float)
    raw = bundle["ensemble_scorer"].score(xgb_p, anom)
    cal = bundle["calibrator"].transform(raw)
    elapsed_sec = time.perf_counter() - t0
    return cal, elapsed_sec


def run_independent_holdout_validation(
    candidate_model_id: str,
    candidate_artifact_path: str | Path,
    profile: str = "lightweight",
    features_dir: str | Path = "data/features",
    phase4_dir: str | Path = "artifacts/phase4",
    acceptance_cfg: dict[str, Any] | None = None,
    holdout_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate model against the active champion on reserved holdout_test."""
    if holdout_df is None:
        holdout_path = Path(features_dir) / f"graph_{profile}" / "holdout_test.parquet"
        holdout_df = pd.read_parquet(holdout_path)

    champ_bundle = joblib.load(Path(phase4_dir) / "phase4_active_bundle.joblib")
    cand_bundle = joblib.load(candidate_artifact_path)

    y_true = holdout_df["is_fraud"].to_numpy(dtype=int)
    amounts = holdout_df["amount"].to_numpy(dtype=float)

    champ_probs, champ_sec = _score_bundle_on_df(champ_bundle, holdout_df)
    champ_thresh = champ_bundle["decision_engine"].thresholds.operating_alert_threshold
    champ_metrics = compute_classification_and_banking_metrics(
        y_true, champ_probs, champ_thresh, amounts=amounts, inference_seconds=champ_sec
    )
    champ_metrics["ece"] = round(compute_ece(y_true, champ_probs), 6)
    champ_segments = evaluate_by_segments(holdout_df, champ_probs, champ_thresh)

    cand_probs, cand_sec = _score_bundle_on_df(cand_bundle, holdout_df)
    cand_probs_repeat, _ = _score_bundle_on_df(cand_bundle, holdout_df.head(min(200, len(holdout_df))))
    reproducible = bool(np.allclose(cand_probs[: len(cand_probs_repeat)], cand_probs_repeat))

    cand_thresh = cand_bundle["decision_engine"].thresholds.operating_alert_threshold
    cand_metrics = compute_classification_and_banking_metrics(
        y_true, cand_probs, cand_thresh, amounts=amounts, inference_seconds=cand_sec
    )
    cand_metrics["ece"] = round(compute_ece(y_true, cand_probs), 6)
    cand_segments = evaluate_by_segments(holdout_df, cand_probs, cand_thresh)

    # Leakage audit on candidate feature list
    forbidden = set(FORBIDDEN_DIRECT_MODEL_COLUMNS) | set(ACCOUNT_GENERATION_RULE_COLUMNS)
    leaked_cols = [c for c in cand_bundle["feature_columns"] if c in forbidden]
    leakage_passed = len(leaked_cols) == 0

    # Acceptance gate checks
    acc = acceptance_cfg or {}
    max_fpr = float(acc.get("max_permitted_fpr", 0.02))
    max_workload = float(acc.get("max_review_workload_per_10k", 180.0))
    max_seg_drop = float(acc.get("max_segment_recall_drop", 0.05))
    max_latency_ms = float(acc.get("max_inference_latency_ms", 50.0))

    latency_per_txn_ms = (cand_sec * 1000.0) / max(len(holdout_df), 1)
    workload_10k = cand_metrics["banking_operational"]["alerts_per_10k_txns"]

    failures: list[str] = []
    if not leakage_passed:
        failures.append(f"Leakage check failed: forbidden columns {leaked_cols}")
    if not reproducible:
        failures.append("Reproducibility check failed on repeated holdout inference.")
    if cand_metrics["false_positive_rate"] > max_fpr:
        failures.append(f"Holdout FPR {cand_metrics['false_positive_rate']:.4f} > max {max_fpr:.4f}")
    if workload_10k > max_workload:
        failures.append(f"Holdout workload {workload_10k:.1f}/10k > max {max_workload:.1f}/10k")
    if latency_per_txn_ms > max_latency_ms:
        failures.append(f"Latency {latency_per_txn_ms:.3f}ms/txn > max {max_latency_ms}ms")
    if cand_metrics["recall"] < champ_metrics["recall"] - 0.01:
        failures.append(
            f"Candidate holdout recall {cand_metrics['recall']:.4f} regressed vs champion {champ_metrics['recall']:.4f}"
        )

    # Segment non-regression check (business & individual personas)
    for seg_key in ("business", "employee"):
        c_seg = cand_segments.get("by_persona", {}).get(seg_key)
        b_seg = champ_segments.get("by_persona", {}).get(seg_key)
        if c_seg and b_seg and b_seg["positive_labels"] >= 5:
            if c_seg["recall"] < b_seg["recall"] - max_seg_drop:
                failures.append(
                    f"Segment '{seg_key}' recall dropped from {b_seg['recall']:.4f} to {c_seg['recall']:.4f}"
                )

    passed = len(failures) == 0

    db_mod.init_db()
    with db_mod.SessionLocal() as db:
        mv = db.get(ModelVersion, candidate_model_id)
        if mv is not None:
            mv.status = "validated" if passed else "rejected"
            mv.validation_metrics = {
                **(mv.validation_metrics or {}),
                "holdout_validation": cand_metrics,
            }
        db.add(
            AuditLog(
                log_id=f"LOG_{uuid.uuid4().hex[:10]}",
                actor="independent_validation",
                action="validate_candidate",
                entity_type="model_version",
                entity_id=candidate_model_id,
                details={"passed": passed, "failures": failures},
            )
        )
        db.commit()

    return {
        "candidate_model_id": candidate_model_id,
        "candidate_model_version": cand_bundle.get("model_version"),
        "champion_model_version": champ_bundle.get("model_version"),
        "holdout_rows": int(len(holdout_df)),
        "passed": passed,
        "failures": failures,
        "leakage_check_passed": leakage_passed,
        "reproducibility_check_passed": reproducible,
        "latency_ms_per_txn": round(latency_per_txn_ms, 5),
        "champion_holdout_metrics": champ_metrics,
        "candidate_holdout_metrics": cand_metrics,
        "champion_holdout_segments": champ_segments,
        "candidate_holdout_segments": cand_segments,
    }
