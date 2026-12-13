"""Banking operational metrics for continuous monitoring (Section 17)."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_banking_operational_metrics(
    y_true_mature: np.ndarray,
    y_prob_mature: np.ndarray,
    amounts_mature: np.ndarray,
    threshold: float,
    total_window_txns: int,
    total_window_alerts: int,
    review_capacity_per_10k: float = 120.0,
) -> dict[str, Any]:
    """Calculate banking workload and detected/missed payment value on mature cohorts.

    Note: Fraudulent payment value detected does NOT equal prevented financial loss.
    """
    y_arr = np.asarray(y_true_mature, dtype=int)
    p_arr = np.asarray(y_prob_mature, dtype=float)
    amt_arr = np.asarray(amounts_mature, dtype=float)
    pred = (p_arr >= threshold).astype(int)

    confirmed_fraud = int((y_arr == 1).sum())
    confirmed_detected = int(((y_arr == 1) & (pred == 1)).sum())
    mature_alerts = int((pred == 1).sum())

    fraud_val_detected = float(amt_arr[(y_arr == 1) & (pred == 1)].sum())
    fraud_val_missed = float(amt_arr[(y_arr == 1) & (pred == 0)].sum())
    genuine_val_flagged = float(amt_arr[(y_arr == 0) & (pred == 1)].sum())

    alert_precision = float(confirmed_detected / mature_alerts) if mature_alerts > 0 else 0.0
    workload_per_10k = (
        float((total_window_alerts / total_window_txns) * 10_000.0)
        if total_window_txns > 0
        else 0.0
    )

    # Recall at fixed review capacity (top K highest-scoring mature transactions)
    k = max(1, int(round((review_capacity_per_10k / 10_000.0) * len(y_arr)))) if len(y_arr) else 0
    if k > 0 and confirmed_fraud > 0:
        top_k_idx = np.argsort(p_arr)[::-1][:k]
        recall_at_cap = float(y_arr[top_k_idx].sum() / confirmed_fraud)
    else:
        recall_at_cap = 0.0

    return {
        "transactions_processed": int(total_window_txns),
        "total_fraud_alerts": int(total_window_alerts),
        "mature_transactions": int(len(y_arr)),
        "confirmed_fraud_count": confirmed_fraud,
        "confirmed_fraud_detected": confirmed_detected,
        "fraudulent_value_detected_eur": round(fraud_val_detected, 2),
        "fraudulent_value_missed_eur": round(fraud_val_missed, 2),
        "genuine_value_flagged_eur": round(genuine_val_flagged, 2),
        "manual_verification_workload_per_10k": round(workload_per_10k, 2),
        "alert_precision": round(alert_precision, 6),
        "recall_at_fixed_review_capacity": round(recall_at_cap, 6),
        "review_capacity_per_10k": review_capacity_per_10k,
        "loss_prevention_disclaimer": (
            "Detected fraudulent payment value is an operational measurement and is not "
            "equated with actual prevented financial loss."
        ),
    }
