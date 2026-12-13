"""Deterministic model performance and segment-level monitoring engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from evaluation.metrics import compute_classification_and_banking_metrics
from fraud_engine.calibration.calibrator import compute_ece
from monitoring.banking_metrics import compute_banking_operational_metrics
from monitoring.delayed_labels import summarize_label_maturity


def _assign_amount_bucket(amounts: pd.Series) -> pd.Series:
    return pd.cut(
        amounts,
        bins=[-0.01, 100.0, 500.0, 2000.0, float("inf")],
        labels=["lt_100", "100_to_500", "500_to_2000", "ge_2000"],
    ).astype(str)


def evaluate_monitoring_window(
    window_df: pd.DataFrame,
    threshold: float,
    review_capacity_per_10k: float = 120.0,
    min_mature_samples: int = 50,
) -> dict[str, Any]:
    """Evaluate deterministic classification, banking, and segment metrics on mature cohorts."""
    maturity_summary = summarize_label_maturity(window_df)
    mature_df = window_df[window_df["label_maturity_status"] == "mature"].copy()

    total_txns = int(len(window_df))
    total_alerts = int((window_df["fraud_probability"] >= threshold).sum()) if total_txns else 0

    if len(mature_df) < min_mature_samples:
        return {
            "sufficient_mature_labels": False,
            "maturity_summary": maturity_summary,
            "overall_metrics": None,
            "banking_metrics": None,
            "segments": {},
            "fraud_types": {},
        }

    y_true = mature_df["confirmed_label"].to_numpy(dtype=int)
    y_prob = mature_df["fraud_probability"].to_numpy(dtype=float)
    amounts = mature_df["amount"].to_numpy(dtype=float)

    overall = compute_classification_and_banking_metrics(
        y_true=y_true,
        y_prob=y_prob,
        threshold=threshold,
        amounts=amounts,
    )
    overall["expected_calibration_error"] = round(compute_ece(y_true, y_prob), 6)

    banking = compute_banking_operational_metrics(
        y_true_mature=y_true,
        y_prob_mature=y_prob,
        amounts_mature=amounts,
        threshold=threshold,
        total_window_txns=total_txns,
        total_window_alerts=total_alerts,
        review_capacity_per_10k=review_capacity_per_10k,
    )

    # Required banking segments (Section 17)
    mature_df = mature_df.reset_index(drop=True)
    mature_df["segment_persona_group"] = np.where(
        mature_df["persona"].astype(str) == "business",
        "small_business",
        "individual_personas",
    )
    mature_df["segment_beneficiary_novelty"] = np.where(
        mature_df["calc_is_new_beneficiary"].to_numpy(dtype=int) == 1,
        "new_beneficiary",
        "existing_beneficiary",
    )
    if "country_type" in mature_df.columns:
        mature_df["segment_geography"] = np.where(
            mature_df["country_type"].astype(str) == "domestic",
            "domestic",
            "cross_border",
        )
    else:
        mature_df["segment_geography"] = "unknown"
    mature_df["segment_amount_range"] = _assign_amount_bucket(mature_df["amount"])

    segments: dict[str, dict[str, Any]] = {}
    for group_col in (
        "segment_persona_group",
        "segment_beneficiary_novelty",
        "segment_geography",
        "segment_amount_range",
    ):
        for seg_val, idx in mature_df.groupby(group_col, observed=True).groups.items():
            pos = idx.to_numpy(dtype=int)
            if len(pos) < 20:
                continue
            segments[f"{group_col}:{seg_val}"] = compute_classification_and_banking_metrics(
                y_true=y_true[pos],
                y_prob=y_prob[pos],
                threshold=threshold,
                amounts=amounts[pos],
            )

    # Fraud subtype evaluation strictly on mature confirmed frauds
    fraud_types: dict[str, Any] = {}
    fraud_mask = y_true == 1
    if np.any(fraud_mask):
        f_df = mature_df.loc[fraud_mask].reset_index(drop=True)
        f_preds = (y_prob[fraud_mask] >= threshold).astype(int)
        f_probs = y_prob[fraud_mask]
        for ftype, idx in f_df.groupby("confirmed_fraud_type", observed=True).groups.items():
            pos = idx.to_numpy(dtype=int)
            cnt = int(len(pos))
            det = int(f_preds[pos].sum())
            fraud_types[str(ftype)] = {
                "count": cnt,
                "detected": det,
                "recall": round(float(det / cnt), 6) if cnt else 0.0,
                "mean_predicted_prob": round(float(f_probs[pos].mean()), 6) if cnt else 0.0,
            }

    return {
        "sufficient_mature_labels": True,
        "maturity_summary": maturity_summary,
        "overall_metrics": overall,
        "banking_metrics": banking,
        "segments": segments,
        "fraud_types": fraud_types,
    }
