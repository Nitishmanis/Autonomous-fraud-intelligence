"""Logistic Regression interpretable baseline for APP fraud detection."""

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
from sklearn.linear_model import LogisticRegression

from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    evaluate_by_segments,
    select_threshold_for_target_fpr,
)

logger = logging.getLogger(__name__)


@dataclass
class TrainedBaselineResult:
    """Artifacts and evaluation metrics for a trained Logistic Regression baseline."""

    model: LogisticRegression
    preprocessor: ColumnTransformer
    threshold: float
    validation_metrics: dict[str, Any]
    monitoring_metrics: dict[str, Any]
    validation_segments: dict[str, Any]
    top_coefficients: list[dict[str, float | str]]
    train_seconds: float


def train_logistic_regression_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    preprocessor: ColumnTransformer,
    feature_columns: list[str],
    c_reg: float = 1.0,
    max_iter: int = 1000,
    target_fpr: float = 0.01,
    random_seed: int = 42,
) -> TrainedBaselineResult:
    """Fit preprocessor + balanced Logistic Regression on train_df and evaluate on val/monitor."""
    t0 = time.perf_counter()
    X_train = preprocessor.fit_transform(train_df[feature_columns])
    y_train = train_df["is_fraud"].to_numpy(dtype=int)

    model = LogisticRegression(
        C=c_reg,
        max_iter=max_iter,
        class_weight="balanced",
        random_state=random_seed,
        solver="lbfgs",
    )
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - t0

    # Validation scoring & threshold selection
    X_val = preprocessor.transform(val_df[feature_columns])
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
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

    # Monitoring-window baseline evaluation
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
    coefs = model.coef_[0]
    order = np.argsort(np.abs(coefs))[::-1][:20]
    top_coefs = [
        {"feature": feature_names[int(i)], "coefficient": round(float(coefs[int(i)]), 6)}
        for i in order
    ]

    logger.info(
        "LogisticRegression trained in %.2fs | val PR-AUC=%s | val recall@%.2f%%FPR=%.4f",
        train_seconds,
        val_metrics["average_precision"],
        target_fpr * 100,
        val_metrics["recall"],
    )

    return TrainedBaselineResult(
        model=model,
        preprocessor=preprocessor,
        threshold=threshold,
        validation_metrics=val_metrics,
        monitoring_metrics=mon_metrics,
        validation_segments=val_segments,
        top_coefficients=top_coefs,
        train_seconds=round(train_seconds, 4),
    )


def save_logistic_baseline(
    result: TrainedBaselineResult,
    output_dir: str | Path = "artifacts/phase1",
) -> Path:
    """Persist trained Logistic Regression model and threshold bundle."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "logistic_regression_baseline.joblib"
    joblib.dump(
        {
            "model": result.model,
            "preprocessor": result.preprocessor,
            "threshold": result.threshold,
        },
        model_path,
    )
    return model_path
