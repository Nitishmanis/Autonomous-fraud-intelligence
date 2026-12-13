"""Primary XGBoost banking fraud detection model (Phase 1 baseline configuration)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier

from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    evaluate_by_segments,
    select_threshold_for_target_fpr,
)

logger = logging.getLogger(__name__)


@dataclass
class TrainedXGBoostResult:
    """Artifacts and evaluation metrics for the Phase 1 XGBoost model."""

    model: XGBClassifier
    preprocessor: ColumnTransformer
    threshold: float
    scale_pos_weight: float
    validation_metrics: dict[str, Any]
    monitoring_metrics: dict[str, Any]
    validation_segments: dict[str, Any]
    feature_importance: list[dict[str, float | str]]
    train_seconds: float


def train_xgboost_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    preprocessor: ColumnTransformer,
    feature_columns: list[str],
    xgb_params: dict[str, Any] | None = None,
    target_fpr: float = 0.01,
    random_seed: int = 42,
) -> TrainedXGBoostResult:
    """Train XGBoost with training-only scale_pos_weight and evaluate on val/monitor."""
    t0 = time.perf_counter()
    X_train = preprocessor.fit_transform(train_df[feature_columns])
    y_train = train_df["is_fraud"].to_numpy(dtype=int)

    X_val = preprocessor.transform(val_df[feature_columns])
    y_val = val_df["is_fraud"].to_numpy(dtype=int)

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    params: dict[str, Any] = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "eval_metric": "aucpr",
        "n_jobs": -1,
        "tree_method": "hist",
        "random_state": random_seed,
        "scale_pos_weight": scale_pos_weight,
        "early_stopping_rounds": 30,
    }
    if xgb_params:
        params.update(xgb_params)
        params.setdefault("scale_pos_weight", scale_pos_weight)
        params.setdefault("random_state", random_seed)
        params.setdefault("tree_method", "hist")

    model = XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    train_seconds = time.perf_counter() - t0

    t_inf_val = time.perf_counter()
    val_probs = model.predict_proba(X_val)[:, 1]
    val_inf_sec = time.perf_counter() - t_inf_val

    threshold = select_threshold_for_target_fpr(y_val, val_probs, target_fpr=target_fpr)
    val_metrics = compute_classification_and_banking_metrics(
        y_true=y_val,
        y_prob=val_probs,
        threshold=threshold,
        amounts=val_df["amount"].to_numpy(),
        inference_seconds=val_inf_sec,
    )
    val_segments = evaluate_by_segments(val_df, val_probs, threshold)

    X_mon = preprocessor.transform(monitor_df[feature_columns])
    y_mon = monitor_df["is_fraud"].to_numpy(dtype=int)
    t_inf_mon = time.perf_counter()
    mon_probs = model.predict_proba(X_mon)[:, 1]
    mon_inf_sec = time.perf_counter() - t_inf_mon

    mon_metrics = compute_classification_and_banking_metrics(
        y_true=y_mon,
        y_prob=mon_probs,
        threshold=threshold,
        amounts=monitor_df["amount"].to_numpy(),
        inference_seconds=mon_inf_sec,
    )

    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1][:25]
    top_importance = [
        {"feature": feature_names[int(i)], "importance": round(float(importances[int(i)]), 6)}
        for i in order
    ]

    logger.info(
        "XGBoost trained in %.2fs (best_iter=%s) | val PR-AUC=%s | val recall@%.2f%%FPR=%.4f",
        train_seconds,
        getattr(model, "best_iteration", None),
        val_metrics["average_precision"],
        target_fpr * 100,
        val_metrics["recall"],
    )

    return TrainedXGBoostResult(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        scale_pos_weight=round(scale_pos_weight, 4),
        validation_metrics=val_metrics,
        monitoring_metrics=mon_metrics,
        validation_segments=val_segments,
        feature_importance=top_importance,
        train_seconds=round(train_seconds, 4),
    )


def save_xgboost_baseline(
    result: TrainedXGBoostResult,
    output_dir: str | Path = "artifacts/phase1",
) -> Path:
    """Persist trained XGBoost model bundle and native XGBoost JSON artifact."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "xgboost_phase1_baseline.joblib"
    joblib.dump(
        {
            "model": result.model,
            "preprocessor": result.preprocessor,
            "threshold": result.threshold,
            "scale_pos_weight": result.scale_pos_weight,
        },
        bundle_path,
    )
    result.model.save_model(str(out_dir / "xgboost_phase1_model.json"))
    return bundle_path
