"""Fraud classification metrics, strict FPR/capacity evaluation, and segment reporting."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def select_threshold_for_target_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float = 0.01,
) -> float:
    """Select the threshold maximizing recall while strictly enforcing FPR <= target_fpr."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    neg_probs = y_prob_arr[y_true_arr == 0]
    if len(neg_probs) == 0:
        return 0.5

    if len(np.unique(y_true_arr)) == 2:
        fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
        valid = np.where((fpr <= target_fpr) & np.isfinite(thresholds))[0]
        if len(valid) > 0:
            best_idx = int(valid[int(np.argmax(tpr[valid]))])
            thr = float(thresholds[best_idx])
            if float((neg_probs >= thr).mean()) <= target_fpr:
                return float(np.clip(thr, 0.0, 1.0))

    for cand in np.unique(neg_probs):
        if float((neg_probs >= cand).mean()) <= target_fpr:
            return float(np.clip(cand, 0.0, 1.0))
    return float(np.nextafter(float(np.max(neg_probs)), np.inf))


def compute_strict_recall_at_fpr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_fpr: float = 0.01,
) -> dict[str, float | None]:
    """Compute retrospective maximum recall strictly subject to FPR <= target_fpr."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    thr = select_threshold_for_target_fpr(y_true_arr, y_prob_arr, target_fpr=target_fpr)
    y_pred = (y_prob_arr >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    pos_count = int(tp + fn)
    neg_count = int(tn + fp)
    actual_fpr = float(fp / neg_count) if neg_count > 0 else None
    rec = float(tp / pos_count) if pos_count > 0 else None
    return {
        "target_fpr": float(target_fpr),
        "threshold": round(float(thr), 6),
        "recall_at_target_fpr": round(rec, 6) if rec is not None else None,
        "actual_fpr": round(actual_fpr, 6) if actual_fpr is not None else None,
    }


def compute_recall_at_review_capacity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_alerts_per_10k: float = 120.0,
) -> dict[str, Any]:
    """Compute recall achieved when flagging only the top-K highest scores within review capacity."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    total = int(len(y_true_arr))
    pos_count = int((y_true_arr == 1).sum())
    neg_count = int((y_true_arr == 0).sum())
    max_reviews = int(np.floor(total * (max_alerts_per_10k / 10_000.0)))

    if total == 0 or pos_count == 0:
        return {
            "max_alerts_per_10k": float(max_alerts_per_10k),
            "max_reviews_allowed": max_reviews,
            "recall_at_capacity": None,
            "precision_at_capacity": None,
            "fpr_at_capacity": 0.0 if neg_count > 0 else None,
            "max_theoretical_recall_at_capacity": None,
        }

    k = min(max_reviews, total)
    if k <= 0:
        tp = 0
        fp = 0
    else:
        top_idx = np.argsort(-y_prob_arr, kind="mergesort")[:k]
        tp = int((y_true_arr[top_idx] == 1).sum())
        fp = int(k - tp)

    return {
        "max_alerts_per_10k": float(max_alerts_per_10k),
        "max_reviews_allowed": int(k),
        "tp_at_capacity": int(tp),
        "fp_at_capacity": int(fp),
        "recall_at_capacity": round(float(tp / pos_count), 6),
        "precision_at_capacity": round(float(tp / k), 6) if k > 0 else 0.0,
        "fpr_at_capacity": round(float(fp / neg_count), 6) if neg_count > 0 else None,
        "max_theoretical_recall_at_capacity": round(float(min(k, pos_count) / pos_count), 6),
    }


def select_threshold_max_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Select the probability threshold that maximizes validation F1-score."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1_scores = (2.0 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], 1e-12, None
    )
    best_idx = int(np.argmax(f1_scores))
    return float(np.clip(thresholds[best_idx], 1e-4, 1.0 - 1e-4))


def compute_classification_and_banking_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    amounts: np.ndarray | None = None,
    inference_seconds: float | None = None,
) -> dict[str, Any]:
    """Compute binary fraud metrics, confusion matrix, and banking operational metrics.

    When positive_labels == 0 (genuine-only window), recall, FNR, and F1 are strictly
    undefined (None) rather than falsely reported as 0.0.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    total = int(len(y_true_arr))
    pos_count = int(tp + fn)
    neg_count = int(tn + fp)
    alert_count = int(tp + fp)

    fpr = float(fp / neg_count) if neg_count > 0 else None
    fnr = float(fn / pos_count) if pos_count > 0 else None
    recall_val = float(tp / pos_count) if pos_count > 0 else None
    precision_val = (
        float(tp / alert_count)
        if alert_count > 0
        else (0.0 if pos_count > 0 else None)
    )
    f1_val = (
        float(f1_score(y_true_arr, y_pred, zero_division=0))
        if pos_count > 0
        else None
    )
    has_both_classes = len(np.unique(y_true_arr)) == 2

    metrics: dict[str, Any] = {
        "threshold": round(float(threshold), 6),
        "transactions_processed": total,
        "positive_labels": pos_count,
        "negative_labels": neg_count,
        "fraud_alerts": alert_count,
        "alert_rate": round(float(alert_count / total), 6) if total else 0.0,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "precision": round(precision_val, 6) if precision_val is not None else None,
        "recall": round(recall_val, 6) if recall_val is not None else None,
        "recall_defined": pos_count > 0,
        "f1_score": round(f1_val, 6) if f1_val is not None else None,
        "false_positive_rate": round(fpr, 6) if fpr is not None else None,
        "false_negative_rate": round(fnr, 6) if fnr is not None else None,
        "average_precision": (
            round(float(average_precision_score(y_true_arr, y_prob_arr)), 6)
            if has_both_classes
            else None
        ),
        "roc_auc": (
            round(float(roc_auc_score(y_true_arr, y_prob_arr)), 6)
            if has_both_classes
            else None
        ),
        "brier_score": round(float(brier_score_loss(y_true_arr, np.clip(y_prob_arr, 0.0, 1.0))), 6)
        if total > 0
        else None,
    }

    if amounts is not None:
        amt_arr = np.asarray(amounts, dtype=float)
        fraud_detected_val = float(amt_arr[(y_true_arr == 1) & (y_pred == 1)].sum())
        fraud_missed_val = float(amt_arr[(y_true_arr == 1) & (y_pred == 0)].sum())
        genuine_flagged_val = float(amt_arr[(y_true_arr == 0) & (y_pred == 1)].sum())
        metrics["banking_operational"] = {
            "total_amount_eur": round(float(amt_arr.sum()), 2),
            "fraud_amount_detected_eur": round(fraud_detected_val, 2),
            "fraud_amount_missed_eur": round(fraud_missed_val, 2),
            "genuine_amount_flagged_eur": round(genuine_flagged_val, 2),
            "alerts_per_10k_txns": round(float((alert_count / total) * 10_000), 2) if total else 0.0,
        }

    if inference_seconds is not None and total > 0:
        metrics["inference_total_seconds"] = round(float(inference_seconds), 4)
        metrics["inference_ms_per_1k_txns"] = round(
            float((inference_seconds * 1000.0) / (total / 1000.0)), 4
        )

    return metrics


def evaluate_by_segments(
    df: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute segment metrics across customer personas and fraud_type categories."""
    work = df.reset_index(drop=True)
    y_true = work["is_fraud"].to_numpy(dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    persona_metrics: dict[str, Any] = {}
    if "persona" in work.columns:
        for persona, idx in work.groupby("persona", observed=True).groups.items():
            pos = idx.to_numpy(dtype=int)
            persona_metrics[str(persona)] = compute_classification_and_banking_metrics(
                y_true=y_true[pos],
                y_prob=y_prob_arr[pos],
                threshold=threshold,
                amounts=work["amount"].to_numpy()[pos] if "amount" in work.columns else None,
            )

    subtype_recall: dict[str, Any] = {}
    if "fraud_type" in work.columns:
        fraud_mask = y_true == 1
        fraud_df = work.loc[fraud_mask].reset_index(drop=True)
        fraud_preds = y_pred[fraud_mask]
        fraud_probs = y_prob_arr[fraud_mask]
        for ftype, idx in fraud_df.groupby("fraud_type", observed=True).groups.items():
            local_pos = idx.to_numpy(dtype=int)
            cnt = int(len(local_pos))
            detected = int(fraud_preds[local_pos].sum())
            subtype_recall[str(ftype)] = {
                "count": cnt,
                "detected": detected,
                "recall": round(float(detected / cnt), 6) if cnt else None,
                "mean_predicted_prob": round(float(fraud_probs[local_pos].mean()), 6) if cnt else None,
            }

    return {
        "by_persona": persona_metrics,
        "by_fraud_type": subtype_recall,
    }