"""Isolation Forest anomaly detection for unusual account and transfer behaviour."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from evaluation.metrics import (
    compute_classification_and_banking_metrics,
    select_threshold_for_target_fpr,
)

logger = logging.getLogger(__name__)

ReferencePopulation = Literal["legitimate_only", "all_train"]

DEFAULT_ANOMALY_FEATURES: tuple[str, ...] = (
    "log_amount",
    "amount_to_acct_mean_ratio",
    "amount_to_acct_median_ratio",
    "acct_amount_zscore",
    "acct_txn_count_1h",
    "acct_txn_count_24h",
    "acct_txn_count_7d",
    "acct_freq_change_7d_vs_30d",
    "acct_volume_change_7d_vs_30d",
    "acct_interval_ratio",
    "calc_is_new_beneficiary",
    "acct_new_bene_ratio_hist",
    "acct_distinct_beneficiaries_30d",
    "bene_hist_distinct_senders",
    "missing_prior_txn_flag",
)


@dataclass
class IsolationForestBundle:
    """Trained Isolation Forest pipeline with training-reference score normalizer."""

    pipeline: Pipeline
    feature_columns: list[str]
    sorted_ref_raw_scores: np.ndarray
    reference_population: ReferencePopulation
    threshold: float
    validation_metrics: dict[str, Any]
    monitoring_metrics: dict[str, Any]
    train_seconds: float

    def score_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Compute raw anomaly scores where larger values indicate higher abnormality."""
        X = df[self.feature_columns]
        # score_samples returns higher for inliers -> negate so higher = more anomalous
        return -self.pipeline.score_samples(X)

    def score_normalized(self, df: pd.DataFrame) -> np.ndarray:
        """Map raw anomaly scores to [0, 1] empirical percentile against training reference."""
        raw = self.score_raw(df)
        ranks = np.searchsorted(self.sorted_ref_raw_scores, raw, side="right")
        return np.clip(ranks / max(len(self.sorted_ref_raw_scores), 1), 0.0, 1.0)


def train_isolation_forest(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    monitor_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    reference_population: ReferencePopulation = "legitimate_only",
    n_estimators: int = 200,
    max_samples: int | float = 4096,
    contamination: float = 0.005,
    max_features: float = 1.0,
    target_fpr: float = 0.01,
    random_seed: int = 42,
) -> IsolationForestBundle:
    """Train Isolation Forest on behavioural features and evaluate anomaly ranking."""
    cols = [c for c in (feature_columns or list(DEFAULT_ANOMALY_FEATURES)) if c in train_df.columns]
    if not cols:
        raise ValueError("No valid anomaly detection feature columns found in train_df.")

    if reference_population == "legitimate_only":
        ref_df = train_df[train_df["is_fraud"] == 0]
    elif reference_population == "all_train":
        ref_df = train_df
    else:
        raise ValueError(f"Unsupported reference_population: {reference_population}")

    effective_max_samples: int | str = (
        min(int(max_samples), len(ref_df)) if isinstance(max_samples, int) else "auto"
    )

    t0 = time.perf_counter()
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=n_estimators,
                    max_samples=effective_max_samples,
                    contamination=contamination,
                    max_features=max_features,
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(ref_df[cols])
    train_seconds = time.perf_counter() - t0

    ref_raw = -pipeline.score_samples(ref_df[cols])
    sorted_ref = np.sort(ref_raw)

    # Temporary bundle without final metrics to reuse normalization helper
    bundle = IsolationForestBundle(
        pipeline=pipeline,
        feature_columns=cols,
        sorted_ref_raw_scores=sorted_ref,
        reference_population=reference_population,
        threshold=0.99,
        validation_metrics={},
        monitoring_metrics={},
        train_seconds=round(train_seconds, 4),
    )

    t_val = time.perf_counter()
    val_scores = bundle.score_normalized(val_df)
    val_inf_sec = time.perf_counter() - t_val
    y_val = val_df["is_fraud"].to_numpy(dtype=int)

    threshold = select_threshold_for_target_fpr(y_val, val_scores, target_fpr=target_fpr)
    bundle.threshold = threshold
    bundle.validation_metrics = compute_classification_and_banking_metrics(
        y_true=y_val,
        y_prob=val_scores,
        threshold=threshold,
        amounts=val_df["amount"].to_numpy(),
        inference_seconds=val_inf_sec,
    )

    t_mon = time.perf_counter()
    mon_scores = bundle.score_normalized(monitor_df)
    mon_inf_sec = time.perf_counter() - t_mon
    bundle.monitoring_metrics = compute_classification_and_banking_metrics(
        y_true=monitor_df["is_fraud"].to_numpy(dtype=int),
        y_prob=mon_scores,
        threshold=threshold,
        amounts=monitor_df["amount"].to_numpy(),
        inference_seconds=mon_inf_sec,
    )

    logger.info(
        "IsolationForest (%s) trained in %.2fs | val PR-AUC=%s | val ROC-AUC=%s | recall@%.2f%%FPR=%.4f",
        reference_population,
        train_seconds,
        bundle.validation_metrics["average_precision"],
        bundle.validation_metrics["roc_auc"],
        target_fpr * 100,
        bundle.validation_metrics["recall"],
    )
    return bundle


def save_isolation_forest(
    bundle: IsolationForestBundle,
    output_dir: str | Path = "artifacts/phase2",
    filename: str = "isolation_forest.joblib",
) -> Path:
    """Persist trained Isolation Forest bundle."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    joblib.dump(bundle, out_path)
    return out_path
